#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "abi.h"
#include "device.h"
#include "mma_f16.cuh"
#include "resident/attn_split_reduce.cuh"
#include "resident/env_switch.cuh"
#include "resident/hadamard_fwht.cuh"
#include "resident/log_query_scale.cuh"
#include "resident/relative_attention.h"
#include "resident/relative_attention_tile.h"
#include "resident/step_params.h"

namespace {

constexpr int kHeadDim = 128;
constexpr int kMaxHeads = 64;
constexpr int kWordMax = (1 << 30) - 1;
constexpr int kWarp = 32;
constexpr int kWarps = 8;
constexpr int kThreads = kWarps * kWarp;
constexpr int kColumns = kHeadDim / kWarp;
constexpr float kScale = 0.08838834764831844f;  // 1 / sqrt(128)
constexpr float kLog2E = 1.44269504088896340736f;
constexpr float kLn2 = 0.69314718055994530942f;
constexpr float kScaleLog2E = kScale * kLog2E;
constexpr int kKvF32 = INFERENCE_CUDA_RELATIVE_KV_F32;
constexpr int kKvF16 = INFERENCE_CUDA_RELATIVE_KV_F16;
constexpr int kKvInt8 = INFERENCE_CUDA_RELATIVE_KV_INT8;
constexpr int kMaxSplits = INFERENCE_CUDA_RELATIVE_MAX_SPLITS;
static_assert(kMaxSplits <= kHeadDim, "combine reduction maps one thread per split");
constexpr int kSplitWarps = 4;
constexpr int kSplitThreads = kSplitWarps * kWarp;
static_assert(kSplitThreads == kHeadDim, "split-K reduction maps one thread per head channel");
constexpr int kInt8Group = kWarp;
constexpr int kInt8Groups = kHeadDim / kInt8Group;

using Args = inference_cuda_relative_attention_args;

struct Rows {
    int head, kv_head, slot, count;
};

struct Partials {
    float stats[kWarps * 2];
    float values[kWarps * kHeadDim];
};

__device__ float warp_sum(float value) {
#pragma unroll
    for (int offset = kWarp / 2; offset > 0; offset /= 2) {
        value += __shfl_xor_sync(0xffffffffu, value, offset);
    }
    return value;
}

__device__ __forceinline__ float fmax_nan(float a, float b) {
    const float m = fmaxf(a, b);
    const float n = (b != b) ? b : m;
    return (a != a) ? a : n;
}

__device__ __forceinline__ float warp_max_nan(float v) {
#pragma unroll
    for (int offset = kWarp / 2; offset > 0; offset >>= 1) {
        v = fmax_nan(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    return v;
}

__device__ __forceinline__ int8_t quant_int8(float x, float scale_f32, unsigned short scale_bits) {
    if (scale_bits == 0) return 0;
    const int q = __float2int_rn(__fdiv_rn(x, scale_f32));
    return static_cast<int8_t>(max(-127, min(127, q)));
}

// Slot-major split-plane Int8G32 ring layout inside each K or V plane (`capacity * kv_heads * 136`
// bytes total): `codes[capacity][kv_heads][128]` followed by `scales[capacity][kv_heads][4]`.
// Keeping each (slot, kv_head) code block 128-byte aligned unlocks 16-byte DRAM bursts (`uint4`
// and `cp.async.cg`) without changing the total ring footprint.
__device__ __forceinline__ int8_t *int8_codes_ptr(void *ring, size_t slot, int kv_heads,
                                                  int kv_head) {
    return static_cast<int8_t *>(ring) + (slot * kv_heads + kv_head) * kHeadDim;
}

__device__ __forceinline__ const int8_t *int8_codes_ptr(const void *ring, size_t slot, int kv_heads,
                                                        int kv_head) {
    return static_cast<const int8_t *>(ring) + (slot * kv_heads + kv_head) * kHeadDim;
}

__device__ __forceinline__ __half *int8_scales_ptr(void *ring, int capacity, size_t slot,
                                                   int kv_heads, int kv_head) {
    char *scales_base = static_cast<char *>(ring) + size_t(capacity) * kv_heads * kHeadDim;
    return reinterpret_cast<__half *>(scales_base) + (slot * kv_heads + kv_head) * kInt8Groups;
}

__device__ __forceinline__ const __half *int8_scales_ptr(const void *ring, int capacity,
                                                         size_t slot, int kv_heads, int kv_head) {
    const char *scales_base =
        static_cast<const char *>(ring) + size_t(capacity) * kv_heads * kHeadDim;
    return reinterpret_cast<const __half *>(scales_base) +
           (slot * kv_heads + kv_head) * kInt8Groups;
}

// Writes one element of one head into the K or V ring. For Int8, every warp of 32 lanes must be
// full and cover one 32-element group of the same head so the warp max reduction is convergent.
template <int Fmt>
__device__ __forceinline__ void store_ring_elem(void *ring, int capacity, size_t slot, int kv_heads,
                                                int kv_head, int dim, float x) {
    if constexpr (Fmt == kKvF32) {
        static_cast<float *>(ring)[(slot * kv_heads + kv_head) * kHeadDim + dim] = x;
    } else if constexpr (Fmt == kKvF16) {
        static_cast<__half *>(ring)[(slot * kv_heads + kv_head) * kHeadDim + dim] =
            __float2half_rn(x);
    } else {
        int8_t *codes = int8_codes_ptr(ring, slot, kv_heads, kv_head);
        __half *scales = int8_scales_ptr(ring, capacity, slot, kv_heads, kv_head);
        const float amax = warp_max_nan(fabsf(x));
        const __half hs = __float2half_rn(__fdiv_rn(amax, 127.f));
        const unsigned short bits = __half_as_ushort(hs);
        const float s = __half2float(hs);
        codes[dim] = quant_int8(x, s, bits);
        if ((dim & (kInt8Group - 1)) == 0) {
            scales[dim / kInt8Group] = hs;
        }
    }
}

// The lane's columns of one staged f32 K or V row.
__device__ __forceinline__ void load_f32_columns(const float *row, float (&out)[kColumns]) {
    const int lane = threadIdx.x % kWarp;
#pragma unroll
    for (int i = 0; i < kColumns; ++i) {
        out[i] = row[lane + i * kWarp];
    }
}

// The lane's columns of one ring K or V head in format Fmt.
template <int Fmt>
__device__ __forceinline__ void load_ring_columns(const void *ring, int capacity, size_t slot,
                                                  int kv_heads, int kv_head,
                                                  float (&out)[kColumns]) {
    const int lane = threadIdx.x % kWarp;
    if constexpr (Fmt == kKvF32) {
        const float *row = static_cast<const float *>(ring) + (slot * kv_heads + kv_head) * kHeadDim;
        load_f32_columns(row, out);
    } else if constexpr (Fmt == kKvF16) {
        const __half *row =
            static_cast<const __half *>(ring) + (slot * kv_heads + kv_head) * kHeadDim;
#pragma unroll
        for (int i = 0; i < kColumns; ++i) {
            out[i] = __half2float(row[lane + i * kWarp]);
        }
    } else {
        const int8_t *codes = int8_codes_ptr(ring, slot, kv_heads, kv_head);
        const __half *scales = int8_scales_ptr(ring, capacity, slot, kv_heads, kv_head);
#pragma unroll
        for (int i = 0; i < kColumns; ++i) {
            out[i] = float(codes[lane + i * kWarp]) * __half2float(scales[i]);
        }
    }
}

template <bool Enabled>
struct Kv0Rot {
    __align__(16) float buf[2][kHeadDim];
};

template <>
struct Kv0Rot<false> {};

__device__ __forceinline__ float fwht_sign(uint64_t seed, int dim) {
    return (seed == inference::kHadamardSkipSeed) ? 1.0f
                                                 : inference::hadamard_rademacher_sign(seed, dim);
}

template <int Fmt, bool HasHadamard = false>
struct SerialKv {
    const float (*kv0_rot)[kHeadDim];
    __device__ __forceinline__ void operator()(const Args &a, const Rows &r, int distance,
                                               float (&key)[kColumns],
                                               float (&value)[kColumns]) const {
        if (distance == 0) {
            if constexpr (HasHadamard) {
                load_f32_columns(kv0_rot[0], key);
                load_f32_columns(kv0_rot[1], value);
            } else {
                load_f32_columns(a.k + r.kv_head * kHeadDim, key);
                load_f32_columns(a.v + r.kv_head * kHeadDim, value);
            }
        } else {
            const int row = r.slot - distance;
            const size_t slot = row < 0 ? row + a.capacity : row;
            load_ring_columns<Fmt>(a.keys, a.capacity, slot, a.kv_heads, r.kv_head, key);
            load_ring_columns<Fmt>(a.values, a.capacity, slot, a.kv_heads, r.kv_head, value);
        }
    }
};

// The score of the row at `distance`: the scaled QK dot of the lane's key columns, summed across
// the warp, plus the learned bias. `biases` is the block's table of the bias by distance, or null
// when the warp sums each bias itself.
__device__ __forceinline__ float row_score(const Args &a, const float (&query)[kColumns], float rel,
                                           int distance, const float (&key)[kColumns],
                                           const float *biases) {
    const int lane = threadIdx.x % kWarp;
    float dot = 0.f;
#pragma unroll
    for (int i = 0; i < kColumns; ++i) {
        dot = fmaf(query[i], key[i], dot);
    }
    float bias = 0.f;
    if (distance < a.relative_extent) {
        if (biases != nullptr) {
            bias = biases[distance];
        } else {
            const float term = lane < a.relative_dims
                                   ? rel * a.table[size_t(lane) * a.relative_extent + distance]
                                   : 0.f;
            bias = warp_sum(term);
        }
    }
    return kScale * warp_sum(dot) + bias;
}

// The most query heads of one K/V group a block serves. Each K/V row a warp loads is scored and
// folded for every head of the block, so the rows cross the cache once per group instead of once
// per head; four heads bound the block's partials and bias tables in shared memory.
constexpr int kMaxBlockHeads = 4;

// The heads per block for a group of `group` query heads: its largest divisor up to the bound.
int block_heads(int group) {
    for (int heads = kMaxBlockHeads; heads > 1; --heads) {
        if (group % heads == 0) return heads;
    }
    return 1;
}

// The bias table covers extents up to kBiasRows. Below kBiasMinRows rows the warps sum each bias
// themselves, which costs less than a fill and a barrier.
constexpr int kBiasRows = 1024;
constexpr int kBiasMinRows = 64;

__device__ bool bias_table(const Args &a, int count) {
    return a.relative_extent <= kBiasRows && count >= kBiasMinRows;
}

// The relative bias of each distance below min(extent, count), one thread per distance. The adds
// follow warp_sum's butterfly (lanes at or past relative_dims add zero), so every score keeps the
// bits of the warp-summed bias; the explicit roundings keep the products and sums from contracting
// into FMAs the shuffled form cannot form. The caller synchronizes the block before reading it.
__device__ void fill_biases(const Args &a, int head, int count, float *biases, int first = 0) {
    const int rows = min(a.relative_extent, count);
    for (int distance = first + threadIdx.x; distance < rows; distance += kThreads) {
        float v[kWarp];
#pragma unroll
        for (int l = 0; l < kWarp; ++l) {
            v[l] = l < a.relative_dims
                       ? __fmul_rn(a.relative[head * a.relative_dims + l],
                                   a.table[size_t(l) * a.relative_extent + distance])
                       : 0.f;
        }
#pragma unroll
        for (int offset = kWarp / 2; offset > 0; offset /= 2) {
#pragma unroll
            for (int l = 0; l < offset; ++l) v[l] = __fadd_rn(v[l], v[l + offset]);
        }
        biases[distance] = v[0];
    }
}

// Rows a warp loads and scores before it folds them. The loads and the scores of a batch do not
// depend on the running partial, so they are issued together; the folds then run in distance
// order, as one row at a time would, so the results keep their bits.
constexpr int kBatch = 4;

// One warp computes the weighted sum over its interleaved subset of newest-first rows: warp w
// adds the distances w, w + kWarps, ... for each of the H heads from r.head, which share the
// K/V head. Each head folds the rows in the order a block of its own would, from its own state,
// so its result keeps its bits. Only the source addresses vary by reader; the FP32 recurrence and
// order do not. `biases` holds each head's table, or is null when the warps sum each bias.
template <int H, class ReadKv, bool HasHadamard = false>
__device__ void partial(const Args &a, const Rows &r, Partials (&p)[H], ReadKv read_kv,
                        const float (*biases)[kBiasRows]) {
    const int lane = threadIdx.x % kWarp, warp = threadIdx.x / kWarp;
    float query[H][kColumns];
    float acc[H][kColumns] = {};
    float rel[H], peak[H], sum[H];
#pragma unroll
    for (int h = 0; h < H; ++h) {
        const int head = r.head + h;
#pragma unroll
        for (int i = 0; i < kColumns; ++i) {
            query[h][i] = a.q[head * kHeadDim + lane + i * kWarp];
        }
        if constexpr (HasHadamard) {
            inference::fwht_128_warp_strided(query[h], a.hadamard_sign_seed, true);
        }
        rel[h] = lane < a.relative_dims ? a.relative[head * a.relative_dims + lane] : 0.f;
        peak[h] = -INFINITY;
        sum[h] = 0.f;
    }
    for (int first = warp; first < r.count; first += kWarps * kBatch) {
        float keys[kBatch][kColumns], values[kBatch][kColumns];
#pragma unroll
        for (int j = 0; j < kBatch; ++j) {
            const int distance = first + j * kWarps;
            if (distance < r.count) {
                read_kv(a, r, distance, keys[j], values[j]);
            }
        }
#pragma unroll
        for (int h = 0; h < H; ++h) {
            const float *table = biases == nullptr ? nullptr : biases[h];
            float scores[kBatch];
#pragma unroll
            for (int j = 0; j < kBatch; ++j) {
                const int distance = first + j * kWarps;
                scores[j] = distance < r.count
                                ? row_score(a, query[h], rel[h], distance, keys[j], table)
                                : -INFINITY;
            }
#pragma unroll
            for (int j = 0; j < kBatch; ++j) {
                const float score = scores[j];
                if (score == -INFINITY) continue;
                const float next = fmaxf(peak[h], score);
                const float correction = expf(peak[h] - next);
                const float mass = expf(score - next);
                sum[h] = fmaf(sum[h], correction, mass);
#pragma unroll
                for (int i = 0; i < kColumns; ++i) {
                    acc[h][i] = fmaf(mass, values[j][i], acc[h][i] * correction);
                }
                peak[h] = next;
            }
        }
    }
#pragma unroll
    for (int h = 0; h < H; ++h) {
        if (lane == 0) {
            p[h].stats[warp * 2] = peak[h];
            p[h].stats[warp * 2 + 1] = sum[h];
        }
#pragma unroll
        for (int i = 0; i < kColumns; ++i) {
            p[h].values[warp * kHeadDim + lane + i * kWarp] = acc[h][i];
        }
    }
}

// The caller synchronizes the block between two calls: they share the scratch below.
template <bool HasHadamard = false>
__device__ void finish(const Args &a, const Rows &r, const Partials &p) {
    __shared__ float sums[kWarps], masses[kWarps], maxima[kWarps];
    __shared__ float fwht_smem[HasHadamard ? kHeadDim : 1];
    const int d = threadIdx.x;
    const int active = min(kWarps, r.count);
    const float sink = a.sinks[r.head];
    const float peak = fmaxf(sink, inference::attn_split_max<kThreads>(
                                      d, active, p.stats, 2, sums, maxima));
    if (d < active) masses[d] = expf(p.stats[d * 2] - peak);
    __syncthreads();
    float un_gated = 0.f;
    if (d < kHeadDim) {
        float sum, value;
        inference::attn_split_sum(active, expf(sink - peak), masses, sums, p.values + d,
                                  kHeadDim, sum, value);
        un_gated = value / sum;
    }
    if constexpr (HasHadamard) {
        un_gated = inference::fwht_block<kHeadDim>(un_gated, fwht_smem) *
                   fwht_sign(a.hadamard_sign_seed, d);
    }
    if (d < kHeadDim) {
        const int out = r.head * kHeadDim + d;
        const float gate_logit = a.gates[out];
        const float gate = 1.f / (1.f + expf(-gate_logit));
        const float result = un_gated * gate;
        // A resident gate can bypass host readback; sigmoid alone masks infinite logits.
        if (!isfinite(result) || !isfinite(gate_logit) || (d == 0 && !isfinite(sink))) {
            atomicOr(a.status, INFERENCE_CUDA_STATUS_INVALID_STEP_STATE);
        }
        a.out[out] = result;
    }
}

// Finishes the H heads from r.head, one after another.
template <int H, bool HasHadamard = false>
__device__ void finish_heads(const Args &a, const Rows &r, const Partials (&p)[H]) {
#pragma unroll
    for (int h = 0; h < H; ++h) {
        finish<HasHadamard>(a, Rows{r.head + h, r.kv_head, r.slot, r.count}, p[h]);
        if (h + 1 < H) __syncthreads();
    }
}

// Block b serves query head b. A decode step scores one row per head, so a block per head keeps
// the grid as wide as the heads; grouping them (as the prompt tiles do) would leave most of the
// device idle for the sake of K/V rows that the cache serves to the group's other blocks anyway.
template <int Fmt, bool HasHadamard = false>
__global__ void relative_attention(Args a) {
    __shared__ Partials p[1];
    __shared__ float biases[1][kBiasRows];
    __shared__ Kv0Rot<HasHadamard> kv0_rot;
    const int pos = *a.pos, head = blockIdx.x, d = threadIdx.x;
    if (pos < 0 || pos >= kWordMax) {
        if (head == 0 && d == 0) atomicOr(a.status, INFERENCE_CUDA_STATUS_INVALID_STEP_STATE);
        return;
    }
    const int group = a.query_heads / a.kv_heads;
    const Rows r{head, head / group, pos % a.capacity, min(pos + 1, a.capacity)};
    if constexpr (HasHadamard) {
        const int warp = d / kWarp, lane = d % kWarp;
        if (warp < 2) {
            float v4[kColumns];
            load_f32_columns((warp == 0 ? a.k : a.v) + r.kv_head * kHeadDim, v4);
            inference::fwht_128_warp_strided(v4, a.hadamard_sign_seed, true);
#pragma unroll
            for (int i = 0; i < kColumns; ++i) {
                kv0_rot.buf[warp][lane + i * kWarp] = v4[i];
            }
        }
        __syncthreads();
    }
    // Only the first query head in each group writes the current cache row. All
    // blocks read the current K/V directly and read the cache only for older rows.
    if (head % group == 0 && d < kHeadDim) {
        if constexpr (HasHadamard) {
            store_ring_elem<Fmt>(a.keys, a.capacity, size_t(r.slot), a.kv_heads, r.kv_head, d,
                                 kv0_rot.buf[0][d]);
            store_ring_elem<Fmt>(a.values, a.capacity, size_t(r.slot), a.kv_heads, r.kv_head, d,
                                 kv0_rot.buf[1][d]);
        } else {
            const int src = r.kv_head * kHeadDim + d;
            store_ring_elem<Fmt>(a.keys, a.capacity, size_t(r.slot), a.kv_heads, r.kv_head, d,
                                 a.k[src]);
            store_ring_elem<Fmt>(a.values, a.capacity, size_t(r.slot), a.kv_heads, r.kv_head, d,
                                 a.v[src]);
        }
    }
    const bool table = bias_table(a, r.count);
    if (table) {
        fill_biases(a, head, r.count, biases[0]);
        __syncthreads();
    }
    const float (*rot_ptr)[kHeadDim] = nullptr;
    if constexpr (HasHadamard) {
        rot_ptr = kv0_rot.buf;
    }
    partial<1, SerialKv<Fmt, HasHadamard>, HasHadamard>(
        a, r, p, SerialKv<Fmt, HasHadamard>{rot_ptr}, table ? biases : nullptr);
    __syncthreads();
    finish<HasHadamard>(a, r, p[0]);
}

__device__ int row_stride(int stride, int width) { return stride == 0 ? width : stride; }

template <int Fmt, bool HasHadamard = false>
struct SnapshotKv {
    int query, stride;
    __device__ __forceinline__ void operator()(const Args &a, const Rows &r, int distance,
                                               float (&key)[kColumns],
                                               float (&value)[kColumns]) const {
        const auto src = snapshot::source(query, r.slot, distance, a.capacity);
        if (src.staged) {
            const size_t offset = size_t(src.row) * stride + r.kv_head * kHeadDim;
            load_f32_columns(a.k + offset, key);
            load_f32_columns(a.v + offset, value);
            if constexpr (HasHadamard) {
                inference::fwht_128_warp_strided(key, a.hadamard_sign_seed, true);
                inference::fwht_128_warp_strided(value, a.hadamard_sign_seed, true);
            }
        } else {
            load_ring_columns<Fmt>(a.keys, a.capacity, size_t(src.row), a.kv_heads, r.kv_head, key);
            load_ring_columns<Fmt>(a.values, a.capacity, size_t(src.row), a.kv_heads, r.kv_head,
                                   value);
        }
    }
};

// Block (b, query) serves the H query heads from b * H.
template <int H, int Fmt, bool HasHadamard = false>
__global__ void snapshot_queries(Args a, int first, int input_stride, int query_stride,
                                 int side_stride) {
    __shared__ Partials p[H];
    __shared__ float biases[H][kBiasRows];
    const int query = blockIdx.y, head = blockIdx.x * H, pos = first + query;
    a.status += query;
    const int channels = a.query_heads * kHeadDim;
    a.out += query * channels;
    if (a.pos[query * row_stride(input_stride, 1)] != pos) {
        if (head == 0 && threadIdx.x == 0) atomicOr(a.status, INFERENCE_CUDA_STATUS_INVALID_STEP_STATE);
        // Output projection can already be queued. Give it initialized inputs even
        // though the host will discard the whole tile based on status.
        if (threadIdx.x < kHeadDim) {
#pragma unroll
            for (int h = 0; h < H; ++h) a.out[(head + h) * kHeadDim + threadIdx.x] = 0.f;
        }
        return;
    }
    const int group = a.query_heads / a.kv_heads;
    const Rows r{head, head / group, pos % a.capacity, min(pos + 1, a.capacity)};
    // K/V stay at the tile base; the reader chooses a staged row or the pre-tile ring.
    a.q += query * row_stride(query_stride, channels);
    a.relative += query * row_stride(query_stride, a.query_heads * a.relative_dims);
    a.sinks += query * row_stride(side_stride, a.query_heads);
    a.gates += query * row_stride(side_stride, channels);
    const bool table = bias_table(a, r.count);
    if (table) {
#pragma unroll
        for (int h = 0; h < H; ++h) fill_biases(a, head + h, r.count, biases[h]);
        __syncthreads();
    }
    partial<H, SnapshotKv<Fmt, HasHadamard>, HasHadamard>(
        a, r, p, SnapshotKv<Fmt, HasHadamard>{query, row_stride(input_stride, a.kv_heads * kHeadDim)},
        table ? biases : nullptr);
    __syncthreads();
    finish_heads<H, HasHadamard>(a, r, p);
}

// The tensor-core form of a snapshot tile: block (head_group, b) serves query rows
// 64 b .. 64 b + 63 of H query heads sharing one K/V head, 4 warps (16 rows/warp) per query head,
// over every key any of them sees, 32 keys a step. Q, K, V, the probabilities, the relative
// coefficients and the bias table enter the MMAs rounded to f16; scores, the online softmax, the
// sink and the outputs stay f32. Bias-free prefix tiles (d_lo >= relative_extent) skip the bias
// table, bias MMAs and causal masks, and pipeline F16/Int8 ring tiles via cp.async on sm_80+.
constexpr int kTileQueries = 64;
constexpr int kTileKeys = 32;
constexpr int kHeadWarps = kTileQueries / 16;
constexpr int kKeyPitch = kHeadDim + 8;  // halves; 272-byte rows keep ldmatrix rows 16-byte aligned
constexpr int kRelSteps = 2;             // relative dims up to 32, in MMA k-steps of 16
constexpr int kRelPitch = 16 * kRelSteps + 8;
constexpr int kBiasCols = 16 + kTileKeys;  // the 47 distances of one warp, rounded to n8
constexpr int kSliceRows = 16 * (kHeadWarps - 1) + kBiasCols;  // the distances of one head

struct KvStage {
    __half k[kTileKeys][kKeyPitch];
    __half v[kTileKeys][kKeyPitch];
};

struct RawInt8Stage {
    alignas(16) unsigned char kc[kTileKeys][kHeadDim];
    alignas(16) unsigned char vc[kTileKeys][kHeadDim];
    alignas(8) __half ks[kTileKeys][kInt8Groups];
    alignas(8) __half vs[kTileKeys][kInt8Groups];
};
static_assert(kHeadDim % 16 == 0, "RawInt8Stage code rows must stay 16-byte aligned for cp_async16");
static_assert(kInt8Group % 8 == 0, "unpack_int8_8 requires 8-element chunks inside one scale group");

template <int H>
struct TileSmem {
    static constexpr int kBiasSlots = H == 3 ? 6 : 4;
    KvStage kv0;
    union {
        KvStage kv1;
        RawInt8Stage raw_int8;
        struct {
            KvStage kv1;
            RawInt8Stage raw_int8;
        } pipe;
        struct {
            __half table[kSliceRows][kRelPitch];  // distance-major, relative dim contiguous
            union {
                float bias[kBiasSlots][16][kBiasCols];
                float bias_half[H * kHeadWarps][8][kBiasCols];
            };
        } rel;
    };
};
static_assert(sizeof(TileSmem<3>) <= 48 * 1024, "TileSmem<3> must fit in 48 KiB static smem");
static_assert(offsetof(TileSmem<3>, pipe) == sizeof(KvStage),
              "TileSmem pipe.kv1 must immediately follow kv0 for 32-bit smem stage offset");

constexpr int tile_block_heads(int group) {
    if (group % 3 == 0) return 3;
    if (group % 2 == 0) return 2;
    return 1;
}

#if __CUDA_ARCH__ >= 750
using inference::mma::cp_async16;
using inference::mma::cp_async8;
using inference::mma::cp_async_commit;
using inference::mma::cp_async_wait_all;
using inference::mma::cp_async_wait_one;
using inference::mma::ldsm_x4;
using inference::mma::ldsm_x4_trans;
using inference::mma::mma_16816;
using inference::mma::smem_addr;

__device__ __forceinline__ unsigned pack_half2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const unsigned *>(&h);
}

// Converts 4 packed signed int8 codes to two __half2 (lo = [b0, b1], hi = [b2, b3]) scaled by s2.
// Exact for all int8 in [-128, 127]: (x ^ 0x80) in [0, 255]; OR with 0x6400 gives fp16(1152 + x).
__device__ __forceinline__ void i8x4_to_h2x2(uint32_t w, __half2 s2, uint32_t &lo, uint32_t &hi) {
    const uint32_t u = w ^ 0x80808080u;
    const uint32_t p0 = __byte_perm(u, 0x64006400u, 0x7150u);
    const uint32_t p1 = __byte_perm(u, 0x64006400u, 0x7352u);
    const __half2 bias = __halves2half2(__short_as_half(0x6480), __short_as_half(0x6480));
    const __half2 h0 = __hmul2(__hsub2(*reinterpret_cast<const __half2 *>(&p0), bias), s2);
    const __half2 h1 = __hmul2(__hsub2(*reinterpret_cast<const __half2 *>(&p1), bias), s2);
    lo = *reinterpret_cast<const uint32_t *>(&h0);
    hi = *reinterpret_cast<const uint32_t *>(&h1);
}

// The A fragments of 16 rows of a row-major f32 plane (rows past `live` and columns past
// `width` read as zero): k-step s covers columns 16 s .. 16 s + 15.
template <int Steps>
__device__ __forceinline__ void load_rows(const float *const (&row)[2], const bool (&live)[2],
                                          int width, unsigned (&frag)[Steps][4]) {
    const int t = threadIdx.x % 4;
#pragma unroll
    for (int s = 0; s < Steps; ++s) {
#pragma unroll
        for (int part = 0; part < 4; ++part) {
            const int i = part % 2, c = 16 * s + 2 * t + 8 * (part / 2);
            const float lo = live[i] && c < width ? row[i][c] : 0.f;
            const float hi = live[i] && c + 1 < width ? row[i][c + 1] : 0.f;
            frag[s][part] = pack_half2(lo, hi);
        }
    }
}
template <int Fmt>
__device__ __forceinline__ uint2 load_tile_half4(const void *ring, int capacity, size_t slot,
                                                 int kv_heads, int kv_head, int c) {
    if constexpr (Fmt == kKvF32) {
        const float *p = static_cast<const float *>(ring) + (slot * kv_heads + kv_head) * kHeadDim + c;
        return make_uint2(pack_half2(p[0], p[1]), pack_half2(p[2], p[3]));
    } else if constexpr (Fmt == kKvF16) {
        const __half *p =
            static_cast<const __half *>(ring) + (slot * kv_heads + kv_head) * kHeadDim + c;
        const __half2 lo = *reinterpret_cast<const __half2 *>(p);
        const __half2 hi = *reinterpret_cast<const __half2 *>(p + 2);
        return make_uint2(*reinterpret_cast<const unsigned *>(&lo),
                          *reinterpret_cast<const unsigned *>(&hi));
    } else {
        const int8_t *codes = int8_codes_ptr(ring, slot, kv_heads, kv_head);
        const __half *scales = int8_scales_ptr(ring, capacity, slot, kv_heads, kv_head);
        const uint32_t packed = *reinterpret_cast<const uint32_t *>(codes + c);
        const float s = __half2float(scales[c / kInt8Group]);
        const float v0 = float(static_cast<int8_t>(packed & 0xffu)) * s;
        const float v1 = float(static_cast<int8_t>((packed >> 8) & 0xffu)) * s;
        const float v2 = float(static_cast<int8_t>((packed >> 16) & 0xffu)) * s;
        const float v3 = float(static_cast<int8_t>((packed >> 24) & 0xffu)) * s;
        return make_uint2(pack_half2(v0, v1), pack_half2(v2, v3));
    }
}

__device__ __forceinline__ uint4 unpack_int8_8(const unsigned char *codes, const __half *scales,
                                               int c) {
    const uint2 packed = *reinterpret_cast<const uint2 *>(codes + c);
    const float s = __half2float(scales[c / kInt8Group]);
    const float v0 = float(static_cast<int8_t>(packed.x & 0xffu)) * s;
    const float v1 = float(static_cast<int8_t>((packed.x >> 8) & 0xffu)) * s;
    const float v2 = float(static_cast<int8_t>((packed.x >> 16) & 0xffu)) * s;
    const float v3 = float(static_cast<int8_t>((packed.x >> 24) & 0xffu)) * s;
    const float v4 = float(static_cast<int8_t>(packed.y & 0xffu)) * s;
    const float v5 = float(static_cast<int8_t>((packed.y >> 8) & 0xffu)) * s;
    const float v6 = float(static_cast<int8_t>((packed.y >> 16) & 0xffu)) * s;
    const float v7 = float(static_cast<int8_t>((packed.y >> 24) & 0xffu)) * s;
    return make_uint4(pack_half2(v0, v1), pack_half2(v2, v3), pack_half2(v4, v5),
                      pack_half2(v6, v7));
}

template <int Fmt, int Threads>
__device__ __forceinline__ void load_kv_sync_fast(KvStage &dst, const Args &a, int k0, int slot0,
                                                  int first, int last, int kv_head, int kv_stride) {
    if (k0 + kTileKeys - 1 < first) {
        if constexpr (Fmt == kKvF16) {
            if (((uintptr_t(a.keys) | uintptr_t(a.values)) & 15u) == 0 && a.capacity >= kTileKeys) {
                for (int i = threadIdx.x; i < kTileKeys * (kHeadDim / 8); i += Threads) {
                    const int key = i / (kHeadDim / 8), c = 8 * (i % (kHeadDim / 8));
                    int s = slot0 + key;
                    if (s >= a.capacity) s -= a.capacity;
                    const size_t elem = (size_t(s) * a.kv_heads + kv_head) * kHeadDim + c;
                    *reinterpret_cast<uint4 *>(&dst.k[key][c]) = *reinterpret_cast<const uint4 *>(
                        static_cast<const __half *>(a.keys) + elem);
                    *reinterpret_cast<uint4 *>(&dst.v[key][c]) = *reinterpret_cast<const uint4 *>(
                        static_cast<const __half *>(a.values) + elem);
                }
                return;
            }
        } else if constexpr (Fmt == kKvInt8) {
            if (((uintptr_t(a.keys) | uintptr_t(a.values)) & 15u) == 0 && a.capacity >= kTileKeys) {
                constexpr int kChunks = kTileKeys * (kHeadDim / 16);
                for (int i = threadIdx.x; i < kChunks; i += Threads) {
                    const int key = i >> 3;
                    const int off = (i & 7) << 4;
                    const int grp = (i & 7) >> 1;
                    int s = slot0 + key;
                    if (s >= a.capacity) s -= a.capacity;
                    const size_t slot = size_t(s);
                    const uint4 kc = *reinterpret_cast<const uint4 *>(
                        int8_codes_ptr(a.keys, slot, a.kv_heads, kv_head) + off);
                    const __half2 ks2 = __half2half2(
                        int8_scales_ptr(a.keys, a.capacity, slot, a.kv_heads, kv_head)[grp]);
                    uint32_t u0, u1, u2, u3;
                    i8x4_to_h2x2(kc.x, ks2, u0, u1);
                    i8x4_to_h2x2(kc.y, ks2, u2, u3);
                    *reinterpret_cast<uint4 *>(&dst.k[key][off]) = make_uint4(u0, u1, u2, u3);
                    i8x4_to_h2x2(kc.z, ks2, u0, u1);
                    i8x4_to_h2x2(kc.w, ks2, u2, u3);
                    *reinterpret_cast<uint4 *>(&dst.k[key][off + 8]) = make_uint4(u0, u1, u2, u3);

                    const uint4 vc = *reinterpret_cast<const uint4 *>(
                        int8_codes_ptr(a.values, slot, a.kv_heads, kv_head) + off);
                    const __half2 vs2 = __half2half2(
                        int8_scales_ptr(a.values, a.capacity, slot, a.kv_heads, kv_head)[grp]);
                    i8x4_to_h2x2(vc.x, vs2, u0, u1);
                    i8x4_to_h2x2(vc.y, vs2, u2, u3);
                    *reinterpret_cast<uint4 *>(&dst.v[key][off]) = make_uint4(u0, u1, u2, u3);
                    i8x4_to_h2x2(vc.z, vs2, u0, u1);
                    i8x4_to_h2x2(vc.w, vs2, u2, u3);
                    *reinterpret_cast<uint4 *>(&dst.v[key][off + 8]) = make_uint4(u0, u1, u2, u3);
                }
                return;
            }
        }
    }
    const bool wrap_fast = (a.capacity >= kTileKeys);
    for (int i = threadIdx.x; i < kTileKeys * (kHeadDim / 4); i += Threads) {
        const int key = i / (kHeadDim / 4), c = 4 * (i % (kHeadDim / 4)), kp = k0 + key;
        uint2 kh = make_uint2(0u, 0u), vh = make_uint2(0u, 0u);
        if (kp <= last) {
            if (kp >= first) {
                const size_t at = size_t(kp - first) * kv_stride + kv_head * kHeadDim + c;
                kh = make_uint2(pack_half2(a.k[at], a.k[at + 1]),
                                pack_half2(a.k[at + 2], a.k[at + 3]));
                vh = make_uint2(pack_half2(a.v[at], a.v[at + 1]),
                                pack_half2(a.v[at + 2], a.v[at + 3]));
            } else {
                const int s = slot0 + key;
                const size_t slot = wrap_fast
                                        ? size_t(s >= a.capacity ? s - a.capacity : s)
                                        : size_t(kp % a.capacity);
                if constexpr (Fmt == kKvInt8) {
                    const uint32_t pk = *reinterpret_cast<const uint32_t *>(
                        int8_codes_ptr(a.keys, slot, a.kv_heads, kv_head) + c);
                    const __half2 ks2 = __half2half2(
                        int8_scales_ptr(a.keys, a.capacity, slot, a.kv_heads, kv_head)[c / kInt8Group]);
                    i8x4_to_h2x2(pk, ks2, kh.x, kh.y);
                    const uint32_t pv = *reinterpret_cast<const uint32_t *>(
                        int8_codes_ptr(a.values, slot, a.kv_heads, kv_head) + c);
                    const __half2 vs2 = __half2half2(
                        int8_scales_ptr(a.values, a.capacity, slot, a.kv_heads, kv_head)[c / kInt8Group]);
                    i8x4_to_h2x2(pv, vs2, vh.x, vh.y);
                } else {
                    kh = load_tile_half4<Fmt>(a.keys, a.capacity, slot, a.kv_heads, kv_head, c);
                    vh = load_tile_half4<Fmt>(a.values, a.capacity, slot, a.kv_heads, kv_head, c);
                }
            }
        }
        *reinterpret_cast<uint2 *>(&dst.k[key][c]) = kh;
        *reinterpret_cast<uint2 *>(&dst.v[key][c]) = vh;
    }
}

template <int Threads>
__device__ __forceinline__ void load_kv_int8_fast(RawInt8Stage &dst, const Args &a, int slot0,
                                                  int kv_head) {
    constexpr int kChunks = kTileKeys * (kHeadDim / 16);
    if (a.capacity >= kTileKeys) {
#pragma unroll
        for (int i = threadIdx.x; i < kChunks; i += Threads) {
            const int key = i >> 3;
            const int off = (i & 7) << 4;
            int s = slot0 + key;
            if (s >= a.capacity) s -= a.capacity;
            const size_t slot = size_t(s);
            cp_async16(smem_addr(&dst.kc[key][off]),
                       int8_codes_ptr(a.keys, slot, a.kv_heads, kv_head) + off, 16);
            cp_async16(smem_addr(&dst.vc[key][off]),
                       int8_codes_ptr(a.values, slot, a.kv_heads, kv_head) + off, 16);
            if (off == 0) {
                cp_async8(smem_addr(&dst.ks[key][0]),
                          int8_scales_ptr(a.keys, a.capacity, slot, a.kv_heads, kv_head), 8);
                cp_async8(smem_addr(&dst.vs[key][0]),
                          int8_scales_ptr(a.values, a.capacity, slot, a.kv_heads, kv_head), 8);
            }
        }
    } else {
#pragma unroll 1
        for (int i = threadIdx.x; i < kChunks; i += Threads) {
            const int key = i >> 3;
            const int off = (i & 7) << 4;
            const size_t slot = size_t((slot0 + key) % a.capacity);
            cp_async16(smem_addr(&dst.kc[key][off]),
                       int8_codes_ptr(a.keys, slot, a.kv_heads, kv_head) + off, 16);
            cp_async16(smem_addr(&dst.vc[key][off]),
                       int8_codes_ptr(a.values, slot, a.kv_heads, kv_head) + off, 16);
            if (off == 0) {
                cp_async8(smem_addr(&dst.ks[key][0]),
                          int8_scales_ptr(a.keys, a.capacity, slot, a.kv_heads, kv_head), 8);
                cp_async8(smem_addr(&dst.vs[key][0]),
                          int8_scales_ptr(a.values, a.capacity, slot, a.kv_heads, kv_head), 8);
            }
        }
    }
}

__device__ __forceinline__ void st_shared_u4(uint32_t addr, uint32_t x, uint32_t y, uint32_t z,
                                             uint32_t w) {
    asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};"
                 :
                 : "r"(addr), "r"(x), "r"(y), "r"(z), "r"(w)
                 : "memory");
}

template <int Threads>
__device__ __forceinline__ void unpack_kv_int8_fast(const KvStage &kv0, uint32_t wr_off,
                                                    const RawInt8Stage &src) {
    constexpr int kChunks = kTileKeys * (kHeadDim / 16);
#pragma unroll
    for (int i = threadIdx.x; i < kChunks; i += Threads) {
        const int key = i >> 3;
        const int off = (i & 7) << 4;
        const int grp = (i & 7) >> 1;
        const uint4 kc = *reinterpret_cast<const uint4 *>(&src.kc[key][off]);
        const __half2 ks2 = __half2half2(src.ks[key][grp]);
        uint32_t u0, u1, u2, u3;
        const uint32_t k_addr = smem_addr(&kv0.k[key][off]) + wr_off;
        i8x4_to_h2x2(kc.x, ks2, u0, u1);
        i8x4_to_h2x2(kc.y, ks2, u2, u3);
        st_shared_u4(k_addr, u0, u1, u2, u3);
        i8x4_to_h2x2(kc.z, ks2, u0, u1);
        i8x4_to_h2x2(kc.w, ks2, u2, u3);
        st_shared_u4(k_addr + 16u, u0, u1, u2, u3);

        const uint4 vc = *reinterpret_cast<const uint4 *>(&src.vc[key][off]);
        const __half2 vs2 = __half2half2(src.vs[key][grp]);
        const uint32_t v_addr = smem_addr(&kv0.v[key][off]) + wr_off;
        i8x4_to_h2x2(vc.x, vs2, u0, u1);
        i8x4_to_h2x2(vc.y, vs2, u2, u3);
        st_shared_u4(v_addr, u0, u1, u2, u3);
        i8x4_to_h2x2(vc.z, vs2, u0, u1);
        i8x4_to_h2x2(vc.w, vs2, u2, u3);
        st_shared_u4(v_addr + 16u, u0, u1, u2, u3);
    }
}

template <int Fmt, int Threads>
__device__ __forceinline__ void load_kv_sync(KvStage &dst, const Args &a, int k0, int first,
                                             int last, int kv_head, int kv_stride) {
    if (k0 + kTileKeys - 1 < first) {
        if constexpr (Fmt == kKvF16) {
            if (((uintptr_t(a.keys) | uintptr_t(a.values)) & 15u) == 0) {
                for (int i = threadIdx.x; i < kTileKeys * (kHeadDim / 8); i += Threads) {
                    const int key = i / (kHeadDim / 8), c = 8 * (i % (kHeadDim / 8));
                    const size_t slot = size_t((k0 + key) % a.capacity);
                    const size_t elem = (slot * a.kv_heads + kv_head) * kHeadDim + c;
                    *reinterpret_cast<uint4 *>(&dst.k[key][c]) =
                        *reinterpret_cast<const uint4 *>(static_cast<const __half *>(a.keys) + elem);
                    *reinterpret_cast<uint4 *>(&dst.v[key][c]) =
                        *reinterpret_cast<const uint4 *>(static_cast<const __half *>(a.values) +
                                                         elem);
                }
                return;
            }
        } else if constexpr (Fmt == kKvInt8) {
            if (((uintptr_t(a.keys) | uintptr_t(a.values)) & 7u) == 0) {
                for (int i = threadIdx.x; i < kTileKeys * (kHeadDim / 8); i += Threads) {
                    const int key = i / (kHeadDim / 8), c = 8 * (i % (kHeadDim / 8));
                    const size_t slot = size_t((k0 + key) % a.capacity);
                    const auto *kc = reinterpret_cast<const unsigned char *>(
                        int8_codes_ptr(a.keys, slot, a.kv_heads, kv_head));
                    const auto *vc = reinterpret_cast<const unsigned char *>(
                        int8_codes_ptr(a.values, slot, a.kv_heads, kv_head));
                    const __half *ks =
                        int8_scales_ptr(a.keys, a.capacity, slot, a.kv_heads, kv_head);
                    const __half *vs =
                        int8_scales_ptr(a.values, a.capacity, slot, a.kv_heads, kv_head);
                    *reinterpret_cast<uint4 *>(&dst.k[key][c]) = unpack_int8_8(kc, ks, c);
                    *reinterpret_cast<uint4 *>(&dst.v[key][c]) = unpack_int8_8(vc, vs, c);
                }
                return;
            }
        }
    }
    for (int i = threadIdx.x; i < kTileKeys * (kHeadDim / 4); i += Threads) {
        const int key = i / (kHeadDim / 4), c = 4 * (i % (kHeadDim / 4)), kp = k0 + key;
        uint2 kh = make_uint2(0u, 0u), vh = make_uint2(0u, 0u);
        if (kp <= last) {
            if (kp >= first) {
                const size_t at = size_t(kp - first) * kv_stride + kv_head * kHeadDim + c;
                kh = make_uint2(pack_half2(a.k[at], a.k[at + 1]),
                                pack_half2(a.k[at + 2], a.k[at + 3]));
                vh = make_uint2(pack_half2(a.v[at], a.v[at + 1]),
                                pack_half2(a.v[at + 2], a.v[at + 3]));
            } else {
                const size_t slot = size_t(kp % a.capacity);
                kh = load_tile_half4<Fmt>(a.keys, a.capacity, slot, a.kv_heads, kv_head, c);
                vh = load_tile_half4<Fmt>(a.values, a.capacity, slot, a.kv_heads, kv_head, c);
            }
        }
        *reinterpret_cast<uint2 *>(&dst.k[key][c]) = kh;
        *reinterpret_cast<uint2 *>(&dst.v[key][c]) = vh;
    }
}

__device__ __forceinline__ float fast_exp2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

template <int Threads>
__device__ __forceinline__ void load_kv_f16_async(KvStage &dst, const Args &a, int slot0,
                                                  int kv_head) {
    if (slot0 + kTileKeys <= a.capacity) {
        for (int i = threadIdx.x; i < kTileKeys * (kHeadDim / 8); i += Threads) {
            const int key = i / (kHeadDim / 8), c = 8 * (i % (kHeadDim / 8));
            const size_t slot = size_t(slot0 + key);
            const size_t elem = (slot * a.kv_heads + kv_head) * kHeadDim + c;
            cp_async16(smem_addr(&dst.k[key][c]), static_cast<const __half *>(a.keys) + elem, 16);
            cp_async16(smem_addr(&dst.v[key][c]), static_cast<const __half *>(a.values) + elem, 16);
        }
    } else if (a.capacity >= kTileKeys) {
        for (int i = threadIdx.x; i < kTileKeys * (kHeadDim / 8); i += Threads) {
            const int key = i / (kHeadDim / 8), c = 8 * (i % (kHeadDim / 8));
            const int s = slot0 + key;
            const size_t slot = size_t(s >= a.capacity ? s - a.capacity : s);
            const size_t elem = (slot * a.kv_heads + kv_head) * kHeadDim + c;
            cp_async16(smem_addr(&dst.k[key][c]), static_cast<const __half *>(a.keys) + elem, 16);
            cp_async16(smem_addr(&dst.v[key][c]), static_cast<const __half *>(a.values) + elem, 16);
        }
    } else {
        for (int i = threadIdx.x; i < kTileKeys * (kHeadDim / 8); i += Threads) {
            const int key = i / (kHeadDim / 8), c = 8 * (i % (kHeadDim / 8));
            const size_t slot = size_t((slot0 + key) % a.capacity);
            const size_t elem = (slot * a.kv_heads + kv_head) * kHeadDim + c;
            cp_async16(smem_addr(&dst.k[key][c]), static_cast<const __half *>(a.keys) + elem, 16);
            cp_async16(smem_addr(&dst.v[key][c]), static_cast<const __half *>(a.values) + elem, 16);
        }
    }
}

template <int Threads>
__device__ __forceinline__ void load_kv_int8_async(RawInt8Stage &dst, const Args &a, int slot0,
                                                   int kv_head) {
    constexpr int kCodeChunks = kHeadDim / 16;
    auto slot_of = [&](int key) -> size_t {
        if (slot0 + kTileKeys <= a.capacity) return size_t(slot0 + key);
        if (a.capacity >= kTileKeys) {
            const int s = slot0 + key;
            return size_t(s >= a.capacity ? s - a.capacity : s);
        }
        return size_t((slot0 + key) % a.capacity);
    };
    for (int i = threadIdx.x; i < kTileKeys * kCodeChunks; i += Threads) {
        const int key = i / kCodeChunks, off = 16 * (i % kCodeChunks);
        const size_t slot = slot_of(key);
        cp_async16(smem_addr(&dst.kc[key][off]),
                   int8_codes_ptr(a.keys, slot, a.kv_heads, kv_head) + off, 16);
        cp_async16(smem_addr(&dst.vc[key][off]),
                   int8_codes_ptr(a.values, slot, a.kv_heads, kv_head) + off, 16);
    }
    for (int key = threadIdx.x; key < kTileKeys; key += Threads) {
        const size_t slot = slot_of(key);
        cp_async8(smem_addr(&dst.ks[key][0]),
                  int8_scales_ptr(a.keys, a.capacity, slot, a.kv_heads, kv_head), 8);
        cp_async8(smem_addr(&dst.vs[key][0]),
                  int8_scales_ptr(a.values, a.capacity, slot, a.kv_heads, kv_head), 8);
    }
}

template <int Threads>
__device__ __forceinline__ void unpack_kv_int8_smem(KvStage &dst, const RawInt8Stage &src) {
    for (int i = threadIdx.x; i < kTileKeys * (kHeadDim / 8); i += Threads) {
        const int key = i / (kHeadDim / 8), c = 8 * (i % (kHeadDim / 8));
        *reinterpret_cast<uint4 *>(&dst.k[key][c]) = unpack_int8_8(src.kc[key], src.ks[key], c);
        *reinterpret_cast<uint4 *>(&dst.v[key][c]) = unpack_int8_8(src.vc[key], src.vs[key], c);
    }
}

__device__ __forceinline__ void compute_scores_ldsm(const KvStage &kv,
                                                    const unsigned (&qf)[kHeadDim / 16][4],
                                                    float (&s)[kTileKeys / 8][4], int lane,
                                                    uint32_t stage_off = 0u) {
    const int m = lane / 8, row_in_m = lane % 8;
#pragma unroll
    for (int ks = 0; ks < kHeadDim / 16; ++ks) {
        const int col = 16 * ks + 8 * (m % 2);
#pragma unroll
        for (int np = 0; np < kTileKeys / 16; ++np) {
            const int key = 16 * np + 8 * (m / 2) + row_in_m;
            unsigned kf[4];
            ldsm_x4(smem_addr(&kv.k[key][col]) + stage_off, kf);
            mma_16816(s[2 * np], qf[ks], kf[0], kf[1]);
            mma_16816(s[2 * np + 1], qf[ks], kf[2], kf[3]);
        }
    }
}

template <bool Masked>
__device__ __forceinline__ void softmax_and_pv(const KvStage &kv, float (&s)[kTileKeys / 8][4],
                                               float (&peak)[2], float (&mass)[2],
                                               float (&acc)[kHeadDim / 8][4], int lane) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        float top = -INFINITY;
#pragma unroll
        for (int n = 0; n < kTileKeys / 8; ++n) {
            top = fmaxf(top, fmaxf(s[n][2 * i], s[n][2 * i + 1]));
        }
        top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 1));
        top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 2));
        if (top > peak[i]) {
            const float correction = peak[i] == -INFINITY ? 0.f : __expf(peak[i] - top);
            peak[i] = top;
            mass[i] *= correction;
#pragma unroll
            for (int n = 0; n < kHeadDim / 8; ++n) {
                acc[n][2 * i] *= correction;
                acc[n][2 * i + 1] *= correction;
            }
        }
        const float next = peak[i];
#pragma unroll
        for (int n = 0; n < kTileKeys / 8; ++n) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                float &x = s[n][2 * i + e];
                if constexpr (Masked) {
                    x = (x == -INFINITY) ? 0.f : __expf(x - next);
                } else {
                    x = __expf(x - next);
                }
                mass[i] += x;
            }
        }
    }
    // acc += P V, P from the score fragments, V by transposed ldmatrix (matrix m of a load
    // is keys 16 kk + 8 (m % 2) .. + 7 at dims 16 np + 8 (m / 2) .. + 7).
#pragma unroll
    for (int kk = 0; kk < kTileKeys / 16; ++kk) {
        const unsigned p[4] = {pack_half2(s[2 * kk][0], s[2 * kk][1]),
                               pack_half2(s[2 * kk][2], s[2 * kk][3]),
                               pack_half2(s[2 * kk + 1][0], s[2 * kk + 1][1]),
                               pack_half2(s[2 * kk + 1][2], s[2 * kk + 1][3])};
        const int m = lane / 8, key = 16 * kk + 8 * (m % 2) + lane % 8;
#pragma unroll
        for (int np = 0; np < kHeadDim / 16; ++np) {
            unsigned v[4];
            ldsm_x4_trans(smem_addr(&kv.v[key][16 * np + 8 * (m / 2)]), v);
            mma_16816(acc[2 * np], p, v[0], v[1]);
            mma_16816(acc[2 * np + 1], p, v[2], v[3]);
        }
    }
}

/* Phase-1 log2-scaled softmax + P@V: operates on raw (unscaled) MMA scores `s`, keeping `peak`
 * in log2-scaled units (`kScaleLog2E`) to fuse `kScale * log2(e)` into one FFMA + MUFU.EX2. */
template <bool Masked, bool SplitPv = false>
__device__ __forceinline__ void softmax_and_pv_fast(const KvStage &kv, float (&s)[kTileKeys / 8][4],
                                                    float (&peak)[2], float (&mass)[2],
                                                    float (&acc)[kHeadDim / 8][4], int lane,
                                                    uint32_t stage_off = 0u) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        float top = -INFINITY;
#pragma unroll
        for (int n = 0; n < kTileKeys / 8; ++n) {
            top = fmaxf(top, fmaxf(s[n][2 * i], s[n][2 * i + 1]));
        }
        top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 1));
        top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 2));
        if constexpr (Masked) {
            top = (top == -INFINITY) ? -INFINITY : (top * kScaleLog2E);
        } else {
            top *= kScaleLog2E;
        }
        if (top > peak[i]) {
            const float correction = peak[i] == -INFINITY ? 0.f : fast_exp2(peak[i] - top);
            peak[i] = top;
            mass[i] *= correction;
#pragma unroll
            for (int n = 0; n < kHeadDim / 8; ++n) {
                acc[n][2 * i] *= correction;
                acc[n][2 * i + 1] *= correction;
            }
        }
        if constexpr (!SplitPv) {
            const float next = peak[i];
#pragma unroll
            for (int n = 0; n < kTileKeys / 8; ++n) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    float &x = s[n][2 * i + e];
                    if constexpr (Masked) {
                        x = (x == -INFINITY) ? 0.f : fast_exp2(fmaf(x, kScaleLog2E, -next));
                    } else {
                        x = fast_exp2(fmaf(x, kScaleLog2E, -next));
                    }
                    mass[i] += x;
                }
            }
        }
    }
#pragma unroll
    for (int kk = 0; kk < kTileKeys / 16; ++kk) {
        if constexpr (SplitPv) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const float next = peak[i];
#pragma unroll
                for (int dn = 0; dn < 2; ++dn) {
                    const int n = 2 * kk + dn;
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        float &x = s[n][2 * i + e];
                        if constexpr (Masked) {
                            x = (x == -INFINITY) ? 0.f : fast_exp2(fmaf(x, kScaleLog2E, -next));
                        } else {
                            x = fast_exp2(fmaf(x, kScaleLog2E, -next));
                        }
                        mass[i] += x;
                    }
                }
            }
        }
        const unsigned p[4] = {pack_half2(s[2 * kk][0], s[2 * kk][1]),
                               pack_half2(s[2 * kk][2], s[2 * kk][3]),
                               pack_half2(s[2 * kk + 1][0], s[2 * kk + 1][1]),
                               pack_half2(s[2 * kk + 1][2], s[2 * kk + 1][3])};
        const int m = lane / 8, key = 16 * kk + 8 * (m % 2) + lane % 8;
#pragma unroll
        for (int np = 0; np < kHeadDim / 16; ++np) {
            unsigned v[4];
            ldsm_x4_trans(smem_addr(&kv.v[key][16 * np + 8 * (m / 2)]) + stage_off, v);
            mma_16816(acc[2 * np], p, v[0], v[1]);
            mma_16816(acc[2 * np + 1], p, v[2], v[3]);
        }
    }
}
#endif

template <int H, int Fmt, bool FastV2 = false, bool HasHadamard = false>
__global__ void __launch_bounds__(H * kHeadWarps * kWarp)
    snapshot_tile(Args a, int first, int count, int input_stride, int query_stride,
                  int side_stride) {
#if __CUDA_ARCH__ >= 750
    constexpr int kTileWarps = H * kHeadWarps;
    constexpr int kTileThreads = kTileWarps * kWarp;
    constexpr int kBiasSlots = TileSmem<H>::kBiasSlots;
    constexpr int kBiasPasses = (kTileWarps + kBiasSlots - 1) / kBiasSlots;

    __shared__ __align__(16) TileSmem<H> sm;
    const int lane = threadIdx.x % kWarp, warp = threadIdx.x / kWarp, g = lane / 4, t = lane % 4;
    const int h_local = warp / kHeadWarps, w_row = warp % kHeadWarps;
    const int head = int(blockIdx.x) * H + h_local, kv_head = head / (a.query_heads / a.kv_heads);
    const int row0 = int(blockIdx.y) * kTileQueries, rows = min(kTileQueries, count - row0);
    const int channels = a.query_heads * kHeadDim;

    /* Load Q into registers and verify position placement; keep row/live/placed/rf out of
     * live registers during the long Phase-1 key loop to avoid register spilling in H=3. */
    unsigned qf[kHeadDim / 16][4];
    {
        bool live[2];
        const float *q_row[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r = row0 + 16 * w_row + g + 8 * i;
            live[i] = r < count;
            const bool placed =
                live[i] && a.pos[size_t(r) * row_stride(input_stride, 1)] == first + r;
            if (live[i] && !placed && head == 0 && t == 0) {
                atomicOr(a.status + r, INFERENCE_CUDA_STATUS_INVALID_STEP_STATE);
            }
            q_row[i] = a.q + size_t(r) * row_stride(query_stride, channels) + head * kHeadDim;
        }
        if constexpr (HasHadamard) {
#pragma unroll
            for (int row_i = 0; row_i < 2; ++row_i) {
                float qx[32];
#pragma unroll
                for (int n = 0; n < kHeadDim / 8; ++n) {
                    const int c = 8 * n + 2 * t;
                    qx[2 * n + 0] = live[row_i] ? q_row[row_i][c + 0] : 0.f;
                    qx[2 * n + 1] = live[row_i] ? q_row[row_i][c + 1] : 0.f;
                }
                inference::fwht_128_mma_4lane(qx, a.hadamard_sign_seed, true);
#pragma unroll
                for (int s = 0; s < kHeadDim / 16; ++s) {
                    qf[s][row_i] = pack_half2(qx[4 * s + 0], qx[4 * s + 1]);
                    qf[s][2 + row_i] = pack_half2(qx[4 * s + 2], qx[4 * s + 3]);
                }
            }
        } else {
            load_rows<kHeadDim / 16>(q_row, live, kHeadDim, qf);
        }
    }

    float peak[2] = {-INFINITY, -INFINITY}, mass[2] = {0.f, 0.f};
    float acc[kHeadDim / 8][4] = {};
    const int last = first + row0 + rows - 1;  // the newest key of the block
    const int oldest = max(0, first + row0 - a.capacity + 1);

    // Phase 1: bias-free ring prefix tiles where every (row, key) has distance >= relative_extent
    // and every key lies in the pre-tile ring (kp < first).
    const int k_fast_max =
        min(first + row0 - (kTileKeys - 1) - a.relative_extent, first - kTileKeys);
    const int n_fast = k_fast_max >= oldest ? (k_fast_max - oldest) / kTileKeys + 1 : 0;

    auto run_fast_stage_off = [&](uint32_t stage_off, int k0) {
        const bool mask_cap = (first + row0 + kTileQueries - 1 - k0) >= a.capacity;
        float s[kTileKeys / 8][4] = {};
        if constexpr (FastV2) {
            compute_scores_ldsm(sm.kv0, qf, s, lane, stage_off);
            if (__builtin_expect(mask_cap, 0)) {
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int pos = first + row0 + 16 * w_row + g + 8 * i;
#pragma unroll
                    for (int n = 0; n < kTileKeys / 8; ++n) {
#pragma unroll
                        for (int e = 0; e < 2; ++e) {
                            const int j = 8 * n + 2 * t + e;
                            if (pos - (k0 + j) >= a.capacity) s[n][2 * i + e] = -INFINITY;
                        }
                    }
                }
                softmax_and_pv_fast<true, true>(sm.kv0, s, peak, mass, acc, lane, stage_off);
            } else {
                softmax_and_pv_fast<false, true>(sm.kv0, s, peak, mass, acc, lane, stage_off);
            }
        } else {
            if (mask_cap) {
                compute_scores_ldsm(sm.kv0, qf, s, lane, stage_off);
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int pos = first + row0 + 16 * w_row + g + 8 * i;
#pragma unroll
                    for (int n = 0; n < kTileKeys / 8; ++n) {
#pragma unroll
                        for (int e = 0; e < 2; ++e) {
                            const int j = 8 * n + 2 * t + e;
                            if (pos - (k0 + j) >= a.capacity) s[n][2 * i + e] = -INFINITY;
                        }
                    }
                }
                softmax_and_pv_fast<true, false>(sm.kv0, s, peak, mass, acc, lane, stage_off);
            } else {
                compute_scores_ldsm(sm.kv0, qf, s, lane, stage_off);
                softmax_and_pv_fast<false, false>(sm.kv0, s, peak, mass, acc, lane, stage_off);
            }
        }
    };

    auto advance_slot = [&](int slot) -> int {
        slot += kTileKeys;
        if (slot >= a.capacity) {
            slot = (a.capacity >= kTileKeys) ? (slot - a.capacity) : (slot % a.capacity);
        }
        return slot;
    };

    if (n_fast > 0) {
#if __CUDA_ARCH__ >= 800
        const bool f16_async =
            (Fmt == kKvF16) && (((uintptr_t(a.keys) | uintptr_t(a.values)) & 15u) == 0);
        const bool int8_async =
            (Fmt == kKvInt8) && (((uintptr_t(a.keys) | uintptr_t(a.values)) & 15u) == 0);
#else
        const bool f16_async = false;
        const bool int8_async = false;
#endif
        int slot_cur = oldest % a.capacity;
        if (f16_async) {
            load_kv_f16_async<kTileThreads>(sm.kv0, a, slot_cur, kv_head);
            cp_async_commit();
            uint32_t rd_off = 0u;
            for (int step = 0; step < n_fast; ++step) {
                const int k0 = oldest + step * kTileKeys;
                if (step + 1 < n_fast) {
                    slot_cur = advance_slot(slot_cur);
                    load_kv_f16_async<kTileThreads>(rd_off == 0u ? sm.kv1 : sm.kv0, a, slot_cur,
                                                    kv_head);
                    cp_async_commit();
                    cp_async_wait_one();
                } else {
                    cp_async_wait_all();
                }
                __syncthreads();
                run_fast_stage_off(rd_off, k0);
                rd_off ^= uint32_t(sizeof(KvStage));
                __syncthreads();
            }
        } else if (int8_async) {
            if constexpr (FastV2) {
                constexpr uint32_t kStageBytes = uint32_t(sizeof(KvStage));
                load_kv_int8_fast<kTileThreads>(sm.pipe.raw_int8, a, slot_cur, kv_head);
                cp_async_commit();
                cp_async_wait_all();
                __syncwarp();
                unpack_kv_int8_fast<kTileThreads>(sm.kv0, 0u, sm.pipe.raw_int8);
                __syncthreads();
                uint32_t rd_off = 0u;
                for (int step = 0; step < n_fast; ++step) {
                    const int k0 = oldest + step * kTileKeys;
                    const bool has_next = (step + 1) < n_fast;
                    if (has_next) {
                        slot_cur = advance_slot(slot_cur);
                        load_kv_int8_fast<kTileThreads>(sm.pipe.raw_int8, a, slot_cur, kv_head);
                        cp_async_commit();
                    }
                    run_fast_stage_off(rd_off, k0);
                    if (has_next) {
                        cp_async_wait_all();
                        __syncwarp();
                        unpack_kv_int8_fast<kTileThreads>(sm.kv0, rd_off ^ kStageBytes,
                                                          sm.pipe.raw_int8);
                    }
                    rd_off ^= kStageBytes;
                    __syncthreads();
                }
            } else {
                load_kv_int8_async<kTileThreads>(sm.raw_int8, a, slot_cur, kv_head);
                cp_async_commit();
                cp_async_wait_all();
                __syncthreads();
                unpack_kv_int8_smem<kTileThreads>(sm.kv0, sm.raw_int8);
                __syncthreads();
                for (int step = 0; step < n_fast; ++step) {
                    const int k0 = oldest + step * kTileKeys;
                    if (step + 1 < n_fast) {
                        slot_cur = advance_slot(slot_cur);
                        load_kv_int8_async<kTileThreads>(sm.raw_int8, a, slot_cur, kv_head);
                        cp_async_commit();
                    }
                    run_fast_stage_off(0u, k0);
                    if (step + 1 < n_fast) {
                        cp_async_wait_all();
                        __syncthreads();
                        unpack_kv_int8_smem<kTileThreads>(sm.kv0, sm.raw_int8);
                        __syncthreads();
                    } else {
                        __syncthreads();
                    }
                }
            }
        } else {
            const int kv_stride = row_stride(input_stride, a.kv_heads * kHeadDim);
            for (int step = 0; step < n_fast; ++step) {
                const int k0 = oldest + step * kTileKeys;
                if constexpr (FastV2) {
                    load_kv_sync_fast<Fmt, kTileThreads>(sm.kv0, a, k0, slot_cur, first, last,
                                                         kv_head, kv_stride);
                    slot_cur = advance_slot(slot_cur);
                } else {
                    load_kv_sync<Fmt, kTileThreads>(sm.kv0, a, k0, first, last, kv_head, kv_stride);
                }
                __syncthreads();
                run_fast_stage_off(0u, k0);
                __syncthreads();
            }
        }
        /* Convert Phase-1 log2-scaled peaks back to natural-log units for Phase 2 and sink. */
        if (peak[0] > -INFINITY) peak[0] *= kLn2;
        if (peak[1] > -INFINITY) peak[1] *= kLn2;
    }

    // Phase 2: tiles overlapping the relative-bias window or the staged rows of this tile.
    const int k_phase2_start = oldest + n_fast * kTileKeys;
    if (k_phase2_start <= last) {
        const int kv_stride = row_stride(input_stride, a.kv_heads * kHeadDim);
        unsigned rf[kRelSteps][4];
        {
            bool live[2];
            const float *rel_row[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int r = row0 + 16 * w_row + g + 8 * i;
                live[i] = r < count;
                rel_row[i] =
                    a.relative +
                    size_t(r) * row_stride(query_stride, a.query_heads * a.relative_dims) +
                    head * a.relative_dims;
            }
            load_rows<kRelSteps>(rel_row, live, a.relative_dims, rf);
        }

        const bool rel16 = FastV2 && (a.relative_dims <= 16);
        int slot_p2 = (FastV2 && k_phase2_start < first) ? (k_phase2_start % a.capacity) : 0;
        for (int k0 = k_phase2_start; k0 <= last; k0 += kTileKeys) {
            if constexpr (FastV2) {
                load_kv_sync_fast<Fmt, kTileThreads>(sm.kv0, a, k0, slot_p2, first, last, kv_head,
                                                     kv_stride);
                if (k0 + kTileKeys < first) {
                    slot_p2 = advance_slot(slot_p2);
                }
            } else {
                load_kv_sync<Fmt, kTileThreads>(sm.kv0, a, k0, first, last, kv_head, kv_stride);
            }
            const int d_lo = first + row0 - k0 - (kTileKeys - 1);
            const bool has_bias = d_lo < a.relative_extent;
            if (has_bias) {
                const int rel_cols = rel16 ? 16 : (16 * kRelSteps);
                for (int i = threadIdx.x; i < kSliceRows * rel_cols; i += kTileThreads) {
                    const int j = i % kSliceRows, l = i / kSliceRows, d = d_lo + j;
                    const bool on = l < a.relative_dims && d >= 0 && d < a.relative_extent;
                    sm.rel.table[j][l] =
                        __float2half_rn(on ? a.table[size_t(l) * a.relative_extent + d] : 0.f);
                }
            }
            if constexpr (HasHadamard) {
                if (k0 + kTileKeys - 1 >= first) {
                    __syncthreads();
                    const int k_lo = max(0, first - k0);
                    const int k_hi = min(kTileKeys - 1, last - k0);
                    const int c = 4 * lane;
                    for (int key = k_lo + warp; key <= k_hi; key += kTileWarps) {
                        float kv4[4];
                        auto rot_smem = [&](__half (&mat)[kTileKeys][kKeyPitch]) {
                            const __half2 h0 = *reinterpret_cast<const __half2 *>(&mat[key][c]);
                            const __half2 h1 = *reinterpret_cast<const __half2 *>(&mat[key][c + 2]);
                            const float2 f0 = __half22float2(h0);
                            const float2 f1 = __half22float2(h1);
                            kv4[0] = f0.x;
                            kv4[1] = f0.y;
                            kv4[2] = f1.x;
                            kv4[3] = f1.y;
                            inference::fwht_128_warp_contig(kv4, a.hadamard_sign_seed, true);
                            *reinterpret_cast<__half2 *>(&mat[key][c]) =
                                __floats2half2_rn(kv4[0], kv4[1]);
                            *reinterpret_cast<__half2 *>(&mat[key][c + 2]) =
                                __floats2half2_rn(kv4[2], kv4[3]);
                        };
                        rot_smem(sm.kv0.k);
                        rot_smem(sm.kv0.v);
                    }
                }
            }
            __syncthreads();

            float s[kTileKeys / 8][4] = {};
            compute_scores_ldsm(sm.kv0, qf, s, lane);

            if (has_bias) {
                if constexpr (FastV2) {
                    float b_hi[kBiasCols / 8][2];
#pragma unroll
                    for (int n = 0; n < kBiasCols / 8; ++n) {
                        float bn[4] = {};
                        const __half *tr = sm.rel.table[16 * w_row + 8 * n + g];
                        mma_16816(bn, rf[0],
                                  *reinterpret_cast<const unsigned *>(tr + 2 * t),
                                  *reinterpret_cast<const unsigned *>(tr + 2 * t + 8));
                        if (!rel16) {
                            mma_16816(bn, rf[1],
                                      *reinterpret_cast<const unsigned *>(tr + 16 + 2 * t),
                                      *reinterpret_cast<const unsigned *>(tr + 16 + 2 * t + 8));
                        }
                        *reinterpret_cast<float2 *>(&sm.rel.bias_half[warp][g][8 * n + 2 * t]) =
                            make_float2(bn[0], bn[1]);
                        b_hi[n][0] = bn[2];
                        b_hi[n][1] = bn[3];
                    }
                    __syncwarp();
                    {
                        const int r = g, pos = first + row0 + 16 * w_row + r;
#pragma unroll
                        for (int n = 0; n < kTileKeys / 8; ++n) {
#pragma unroll
                            for (int e = 0; e < 2; ++e) {
                                const int j = 8 * n + 2 * t + e, distance = pos - (k0 + j);
                                float &x = s[n][e];
                                x = distance >= 0 && distance < a.capacity && k0 + j <= last
                                        ? fmaf(kScale, x,
                                               sm.rel.bias_half[warp][g][kTileKeys - 1 + r - j])
                                        : -INFINITY;
                            }
                        }
                    }
                    __syncwarp();
#pragma unroll
                    for (int n = 0; n < kBiasCols / 8; ++n) {
                        *reinterpret_cast<float2 *>(&sm.rel.bias_half[warp][g][8 * n + 2 * t]) =
                            make_float2(b_hi[n][0], b_hi[n][1]);
                    }
                    __syncwarp();
                    {
                        const int r = g + 8, pos = first + row0 + 16 * w_row + r;
#pragma unroll
                        for (int n = 0; n < kTileKeys / 8; ++n) {
#pragma unroll
                            for (int e = 0; e < 2; ++e) {
                                const int j = 8 * n + 2 * t + e, distance = pos - (k0 + j);
                                float &x = s[n][2 + e];
                                x = distance >= 0 && distance < a.capacity && k0 + j <= last
                                        ? fmaf(kScale, x,
                                               sm.rel.bias_half[warp][g][kTileKeys - 1 + r - j])
                                        : -INFINITY;
                            }
                        }
                    }
                } else {
#pragma unroll
                    for (int pass = 0; pass < kBiasPasses; ++pass) {
                        const int pass_lo = pass * kBiasSlots;
                        const int pass_hi = pass_lo + kBiasSlots;
                        if (warp >= pass_lo && warp < pass_hi) {
                            const int slot = warp - pass_lo;
                            float b[kBiasCols / 8][4] = {};
#pragma unroll
                            for (int n = 0; n < kBiasCols / 8; ++n) {
                                const __half *tr = sm.rel.table[16 * w_row + 8 * n + g];
#pragma unroll
                                for (int rs = 0; rs < kRelSteps; ++rs) {
                                    mma_16816(b[n], rf[rs],
                                              *reinterpret_cast<const unsigned *>(tr + 16 * rs + 2 * t),
                                              *reinterpret_cast<const unsigned *>(tr + 16 * rs + 2 * t + 8));
                                }
                            }
#pragma unroll
                            for (int n = 0; n < kBiasCols / 8; ++n) {
                                *reinterpret_cast<float2 *>(&sm.rel.bias[slot][g][8 * n + 2 * t]) =
                                    make_float2(b[n][0], b[n][1]);
                                *reinterpret_cast<float2 *>(&sm.rel.bias[slot][g + 8][8 * n + 2 * t]) =
                                    make_float2(b[n][2], b[n][3]);
                            }
                            __syncwarp();
#pragma unroll
                            for (int i = 0; i < 2; ++i) {
                                const int r = g + 8 * i, pos = first + row0 + 16 * w_row + r;
#pragma unroll
                                for (int n = 0; n < kTileKeys / 8; ++n) {
#pragma unroll
                                    for (int e = 0; e < 2; ++e) {
                                        const int j = 8 * n + 2 * t + e, distance = pos - (k0 + j);
                                        float &x = s[n][2 * i + e];
                                        x = distance >= 0 && distance < a.capacity && k0 + j <= last
                                                ? fmaf(kScale, x,
                                                       sm.rel.bias[slot][r][kTileKeys - 1 + r - j])
                                                : -INFINITY;
                                    }
                                }
                            }
                        }
                        if (pass + 1 < kBiasPasses) __syncthreads();
                    }
                }
            } else {
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int r = g + 8 * i, pos = first + row0 + 16 * w_row + r;
#pragma unroll
                    for (int n = 0; n < kTileKeys / 8; ++n) {
#pragma unroll
                        for (int e = 0; e < 2; ++e) {
                            const int j = 8 * n + 2 * t + e, distance = pos - (k0 + j);
                            float &x = s[n][2 * i + e];
                            x = distance >= 0 && distance < a.capacity && k0 + j <= last
                                    ? kScale * x
                                    : -INFINITY;
                        }
                    }
                }
            }

            softmax_and_pv<true>(sm.kv0, s, peak, mass, acc, lane);
            __syncthreads();
        }
    }

    // The sink joins the denominator once; the gate scales each output.
    if constexpr (HasHadamard) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            float ox[32];
#pragma unroll
            for (int n = 0; n < kHeadDim / 8; ++n) {
                ox[2 * n + 0] = acc[n][2 * i + 0];
                ox[2 * n + 1] = acc[n][2 * i + 1];
            }
            inference::fwht_128_mma_4lane(ox, a.hadamard_sign_seed, false);
#pragma unroll
            for (int n = 0; n < kHeadDim / 8; ++n) {
                acc[n][2 * i + 0] = ox[2 * n + 0];
                acc[n][2 * i + 1] = ox[2 * n + 1];
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int r = row0 + 16 * w_row + g + 8 * i;
        const bool live = r < count;
        const bool placed =
            live && a.pos[size_t(r) * row_stride(input_stride, 1)] == first + r;
        float total = mass[i];
        total += __shfl_xor_sync(0xffffffffu, total, 1);
        total += __shfl_xor_sync(0xffffffffu, total, 2);
        if (!live) continue;
        float *out = a.out + size_t(r) * channels + head * kHeadDim;
        if (!placed) {
#pragma unroll
            for (int n = 0; n < kHeadDim / 8; ++n) out[8 * n + 2 * t] = out[8 * n + 2 * t + 1] = 0.f;
            continue;
        }
        const float sink = a.sinks[size_t(r) * row_stride(side_stride, a.query_heads) + head];
        const float top = fmaxf(peak[i], sink);
        const float keep = expf(peak[i] - top);
        const float denominator = fmaf(total, keep, expf(sink - top));
        const float *gates = a.gates + size_t(r) * row_stride(side_stride, channels) + head * kHeadDim;
        bool bad = !isfinite(sink);
#pragma unroll
        for (int n = 0; n < kHeadDim / 8; ++n) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int d = 8 * n + 2 * t + e;
                const float gate_logit = gates[d];
                const float gate = 1.f / (1.f + expf(-gate_logit));
                const float result = (acc[n][2 * i + e] * keep / denominator) * gate;
                bad |= !isfinite(result) || !isfinite(gate_logit);
                out[d] = result;
            }
        }
        if (bad) atomicOr(a.status + r, INFERENCE_CUDA_STATUS_INVALID_STEP_STATE);
    }
#else
    // Never launched below sm_75 (the entry checks the loaded code); refuse the tile if it is.
    if (threadIdx.x == 0) {
        atomicOr(a.status + int(blockIdx.y) * kTileQueries, INFERENCE_CUDA_STATUS_INVALID_STEP_STATE);
    }
#endif
}

template <int Fmt, bool HasHadamard = false>
__global__ void snapshot_commit(Args a, int first, int count, int input_stride) {
    __shared__ int valid;
    __shared__ float smem_rot[HasHadamard ? kWarps : 1][kHeadDim];
    if (threadIdx.x == 0) {
        valid = 1;
        for (int i = 0; i < count; ++i) valid &= (a.status[i] == 0);
    }
    __syncthreads();
    if (!valid) return;
    const int row = snapshot::first_commit(count, a.capacity) + blockIdx.x;
    const size_t slot = size_t((first + row) % a.capacity);
    const int channels = a.kv_heads * kHeadDim;
    if constexpr (HasHadamard) {
        const int warp = threadIdx.x / kWarp, lane = threadIdx.x % kWarp;
        const size_t src_base = size_t(row) * row_stride(input_stride, channels);
        for (int kv_head = warp; kv_head < a.kv_heads; kv_head += kWarps) {
            auto rot_and_store = [&](const float *in_plane, void *out_ring) {
                float v4[kColumns];
                load_f32_columns(in_plane + src_base + kv_head * kHeadDim, v4);
                inference::fwht_128_warp_strided(v4, a.hadamard_sign_seed, true);
#pragma unroll
                for (int i = 0; i < kColumns; ++i) {
                    smem_rot[warp][lane + i * kWarp] = v4[i];
                }
                __syncwarp();
#pragma unroll
                for (int g = 0; g < kInt8Groups; ++g) {
                    const int dim = g * kInt8Group + lane;
                    store_ring_elem<Fmt>(out_ring, a.capacity, slot, a.kv_heads, kv_head, dim,
                                         smem_rot[warp][dim]);
                }
            };
            rot_and_store(a.k, a.keys);
            rot_and_store(a.v, a.values);
        }
    } else {
        for (int d = threadIdx.x; d < channels; d += blockDim.x) {
            const size_t src = size_t(row) * row_stride(input_stride, channels) + d;
            const int kv_head = d / kHeadDim, dim = d % kHeadDim;
            store_ring_elem<Fmt>(a.keys, a.capacity, slot, a.kv_heads, kv_head, dim, a.k[src]);
            store_ring_elem<Fmt>(a.values, a.capacity, slot, a.kv_heads, kv_head, dim, a.v[src]);
        }
    }
}

// The host uses an ordered FP32 sum, not a parallel reduction. Parallelize
// across heads and channels without changing the accumulation or rounding.
// Side rows hold Q, `gap` other words, relative coefficients, sinks and gates.
__global__ void clip_prefill_queries(float *side, const float *scales, uint32_t *status,
                                     int heads, int dims, int gap, float q_limit,
                                     float rel_limit, int first, int log_floor,
                                     float log_alpha) {
    const int row = blockIdx.y, d = threadIdx.x;
    const bool relative = int(blockIdx.x) >= heads;
    const int head = blockIdx.x % heads;
    const int width = relative ? dims : kHeadDim;
    const int query_words = heads * kHeadDim;
    const int stride = 2 * query_words + gap + heads * (dims + 1);
    const int at = (relative ? query_words + gap : 0) + head * width + d;
    const int scale_at = (relative ? query_words : 0) + head * width + d;
    __shared__ float squares[kHeadDim], factor, tau;
    float raw = 0.f, x = 0.f;
    if (d < width) {
        raw = side[row * stride + at];
        x = __fmul_rn(raw, scales[scale_at]);
        squares[d] = __fmul_rn(x, x);
    }
    __syncthreads();
    if (d == 0) {
        float sum = 0.f;
        for (int i = 0; i < width; ++i) sum = __fadd_rn(sum, squares[i]);
        factor = fminf(1.f, __fdiv_rn(relative ? rel_limit : q_limit,
                                      __fadd_rn(__fsqrt_rn(sum), 1.e-6f)));
        tau = log_query_scale(first + row, log_floor, log_alpha);
    }
    __syncthreads();
    float result = __fmul_rn(x, factor);
    if (tau != 1.f) result = __fmul_rn(result, tau);
    // Test the raw projection too: clipping and sigmoid must not mask errors
    // that used to be caught during the projection readback.
    const int invalid = __syncthreads_or(!isfinite(raw) || !isfinite(x) || !isfinite(result));
    if (d == 0 && invalid) atomicOr(status + row, INFERENCE_CUDA_STATUS_INVALID_STEP_STATE);
    if (d < width) side[row * stride + at] = result;
}

// Whether the loaded code of the tensor-core tile kernel was built for sm_75 or later, the
// first PTX with the f16 MMA; older devices take the warp kernel. A failed query is cleared so
// the launch check below does not report it.
template <int H, int Fmt, bool FastV2 = false, bool HasHadamard = false>
bool tensor_core_tile() {
    cudaFuncAttributes attr{};
    if (cudaFuncGetAttributes(&attr, snapshot_tile<H, Fmt, FastV2, HasHadamard>) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return attr.ptxVersion >= 75;
}

// Contiguous 4-float load for lane `threadIdx.x % 32` covering dims `4*lane .. 4*lane + 3`.
__device__ __forceinline__ void load_f32_vec4(const float *row, float (&out)[kColumns]) {
    const int c = kColumns * (threadIdx.x % kWarp);
    if ((uintptr_t(row) & 15u) == 0) {
        const float4 v = *reinterpret_cast<const float4 *>(row + c);
        out[0] = v.x;
        out[1] = v.y;
        out[2] = v.z;
        out[3] = v.w;
    } else {
#pragma unroll
        for (int i = 0; i < kColumns; ++i) out[i] = row[c + i];
    }
}

// Contiguous 4-element coalesced ring load for lane `threadIdx.x % 32` (`4*lane .. 4*lane + 3`).
// All formats stay 4-byte aligned: F32=512B/head, F16=256B/head, Int8=128B codes + 8B scales.
template <int Fmt>
__device__ __forceinline__ void load_ring_vec4(const void *ring, int capacity, size_t slot,
                                               int kv_heads, int kv_head, float (&out)[kColumns]) {
    const int lane = threadIdx.x % kWarp;
    const int c = kColumns * lane;
    if constexpr (Fmt == kKvF32) {
        const float *row = static_cast<const float *>(ring) + (slot * kv_heads + kv_head) * kHeadDim;
        load_f32_vec4(row, out);
    } else if constexpr (Fmt == kKvF16) {
        const __half *row =
            static_cast<const __half *>(ring) + (slot * kv_heads + kv_head) * kHeadDim;
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(row + c));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(row + c + 2));
        out[0] = f0.x;
        out[1] = f0.y;
        out[2] = f1.x;
        out[3] = f1.y;
    } else {
        const int8_t *codes = int8_codes_ptr(ring, slot, kv_heads, kv_head);
        const __half *scales = int8_scales_ptr(ring, capacity, slot, kv_heads, kv_head);
        const uint32_t packed = __ldg(reinterpret_cast<const uint32_t *>(codes) + lane);
        const float s = __half2float(__ldg(scales + (lane >> 3)));
        out[0] = float(static_cast<int8_t>(packed & 0xffu)) * s;
        out[1] = float(static_cast<int8_t>((packed >> 8) & 0xffu)) * s;
        out[2] = float(static_cast<int8_t>((packed >> 16) & 0xffu)) * s;
        out[3] = float(static_cast<int8_t>((packed >> 24) & 0xffu)) * s;
    }
}

template <bool HasBias>
__device__ __forceinline__ float row_score_vec4(const Args &a, const float (&query)[kColumns],
                                                float rel, int distance,
                                                const float (&key)[kColumns]) {
    float dot = 0.f;
#pragma unroll
    for (int i = 0; i < kColumns; ++i) {
        dot = fmaf(query[i], key[i], dot);
    }
    float bias = 0.f;
    if constexpr (HasBias) {
        if (distance < a.relative_extent) {
            const int lane = threadIdx.x % kWarp;
            const float term = lane < a.relative_dims
                                   ? rel * __ldg(a.table + size_t(lane) * a.relative_extent + distance)
                                   : 0.f;
            bias = warp_sum(term);
        }
    }
    return kScale * warp_sum(dot) + bias;
}

template <int H, int Fmt, bool HasBias, bool HasHadamard = false>
__device__ __forceinline__ void partial_split_scan(const Args &a, const Rows &r, int d_begin,
                                                   int d_end, const float (&query)[H][kColumns],
                                                   const float (&rel)[H], float (&acc)[H][kColumns],
                                                   float (&peak)[H], float (&sum)[H],
                                                   const float (*kv0_rot)[kHeadDim]) {
    const int warp = threadIdx.x / kWarp;
    for (int distance = d_begin + warp; distance < d_end; distance += kSplitWarps) {
        float key[kColumns], val[kColumns];
        if (distance == 0) {
            if constexpr (HasHadamard) {
                load_f32_vec4(kv0_rot[0], key);
                load_f32_vec4(kv0_rot[1], val);
            } else {
                load_f32_vec4(a.k + r.kv_head * kHeadDim, key);
                load_f32_vec4(a.v + r.kv_head * kHeadDim, val);
            }
        } else {
            const int row = r.slot - distance;
            const size_t slot = row < 0 ? row + a.capacity : row;
            load_ring_vec4<Fmt>(a.keys, a.capacity, slot, a.kv_heads, r.kv_head, key);
            load_ring_vec4<Fmt>(a.values, a.capacity, slot, a.kv_heads, r.kv_head, val);
        }
#pragma unroll
        for (int h = 0; h < H; ++h) {
            const float score = row_score_vec4<HasBias>(a, query[h], rel[h], distance, key);
            if (score == -INFINITY) continue;
            if (score > peak[h]) {
                const float correction = __expf(peak[h] - score);
                sum[h] = fmaf(sum[h], correction, 1.f);
#pragma unroll
                for (int i = 0; i < kColumns; ++i) {
                    acc[h][i] = fmaf(acc[h][i], correction, val[i]);
                }
                peak[h] = score;
            } else {
                const float mass = __expf(score - peak[h]);
                sum[h] += mass;
#pragma unroll
                for (int i = 0; i < kColumns; ++i) {
                    acc[h][i] = fmaf(mass, val[i], acc[h][i]);
                }
            }
        }
    }
}

// Block (head_group, split) serves H query heads sharing one K/V head over one contiguous slice of
// distances with minimal static shared memory (~2 KiB) and zero local spills for high SM occupancy.
template <int H, int Fmt, bool HasHadamard = false>
__global__ void __launch_bounds__(kSplitThreads, 6)
relative_attention_split(Args a, float * __restrict__ split_scratch, int splits) {
    __shared__ float smem_vals[kSplitWarps * kHeadDim];
    __shared__ float smem_stats[kSplitWarps * 2];
    __shared__ Kv0Rot<HasHadamard> kv0_rot;
    const int pos = *a.pos, head0 = blockIdx.x * H, split = blockIdx.y, d = threadIdx.x;
    if (pos < 0 || pos >= kWordMax) {
        if (head0 == 0 && split == 0 && d == 0) {
            atomicOr(a.status, INFERENCE_CUDA_STATUS_INVALID_STEP_STATE);
        }
        return;
    }
    const int group = a.query_heads / a.kv_heads;
    const int kv_head = head0 / group;
    const Rows r{head0, kv_head, pos % a.capacity, min(pos + 1, a.capacity)};
    const int lane = d % kWarp, warp = d / kWarp;
    if constexpr (HasHadamard) {
        if (split == 0) {
            if (warp < 2) {
                float v4[kColumns];
                load_f32_columns((warp == 0 ? a.k : a.v) + kv_head * kHeadDim, v4);
                inference::fwht_128_warp_strided(v4, a.hadamard_sign_seed, true);
#pragma unroll
                for (int i = 0; i < kColumns; ++i) {
                    kv0_rot.buf[warp][lane + i * kWarp] = v4[i];
                }
            }
            __syncthreads();
            if (head0 % group == 0) {
                store_ring_elem<Fmt>(a.keys, a.capacity, size_t(r.slot), a.kv_heads, kv_head, d,
                                     kv0_rot.buf[0][d]);
                store_ring_elem<Fmt>(a.values, a.capacity, size_t(r.slot), a.kv_heads, kv_head, d,
                                     kv0_rot.buf[1][d]);
            }
        }
    } else if (split == 0 && head0 % group == 0) {
        const int src = kv_head * kHeadDim + d;
        store_ring_elem<Fmt>(a.keys, a.capacity, size_t(r.slot), a.kv_heads, kv_head, d, a.k[src]);
        store_ring_elem<Fmt>(a.values, a.capacity, size_t(r.slot), a.kv_heads, kv_head, d,
                             a.v[src]);
    }
    const int per_split = (r.count + splits - 1) / splits;
    const int d_begin = split * per_split;
    const int d_end = min(r.count, d_begin + per_split);
    const size_t ml_base = size_t(head0) * splits * 2;
    const size_t acc_base =
        size_t(a.query_heads) * splits * 2 + size_t(head0) * splits * kHeadDim;
    if (d_begin >= d_end) {
#pragma unroll
        for (int h = 0; h < H; ++h) {
            if (d == 0) {
                split_scratch[ml_base + (size_t(h) * splits + split) * 2] = -INFINITY;
                split_scratch[ml_base + (size_t(h) * splits + split) * 2 + 1] = 0.f;
            }
            split_scratch[acc_base + (size_t(h) * splits + split) * kHeadDim + d] = 0.f;
        }
        return;
    }
    const bool has_bias = d_begin < a.relative_extent;
    float query[H][kColumns];
    float acc[H][kColumns] = {};
    float rel[H], peak[H], sum[H];
#pragma unroll
    for (int h = 0; h < H; ++h) {
        const int head = r.head + h;
        load_f32_vec4(a.q + head * kHeadDim, query[h]);
        if constexpr (HasHadamard) {
            inference::fwht_128_warp_contig(query[h], a.hadamard_sign_seed, true);
        }
        rel[h] = (has_bias && lane < a.relative_dims) ? a.relative[head * a.relative_dims + lane] : 0.f;
        peak[h] = -INFINITY;
        sum[h] = 0.f;
    }
    const float (*rot_ptr)[kHeadDim] = nullptr;
    if constexpr (HasHadamard) {
        rot_ptr = kv0_rot.buf;
    }
    if (has_bias) {
        partial_split_scan<H, Fmt, true, HasHadamard>(a, r, d_begin, d_end, query, rel, acc, peak,
                                                      sum, rot_ptr);
    } else {
        partial_split_scan<H, Fmt, false, HasHadamard>(a, r, d_begin, d_end, query, rel, acc, peak,
                                                       sum, rot_ptr);
    }
    const int active = min(kSplitWarps, d_end - d_begin);
    const int c = kColumns * lane;
#pragma unroll
    for (int h = 0; h < H; ++h) {
        if (lane == 0) {
            smem_stats[warp * 2] = peak[h];
            smem_stats[warp * 2 + 1] = sum[h];
        }
#pragma unroll
        for (int i = 0; i < kColumns; ++i) {
            smem_vals[warp * kHeadDim + c + i] = acc[h][i];
        }
        __syncthreads();
        float mx = -INFINITY;
#pragma unroll
        for (int w = 0; w < kSplitWarps; ++w) {
            if (w < active) mx = fmax_nan(mx, smem_stats[w * 2]);
        }
        float s_acc = 0.f, v_acc = 0.f;
#pragma unroll
        for (int w = 0; w < kSplitWarps; ++w) {
            if (w < active) {
                const float wm = smem_stats[w * 2];
                const float wt = (mx == -INFINITY || wm == -INFINITY) ? 0.f : expf(wm - mx);
                s_acc = fmaf(wt, smem_stats[w * 2 + 1], s_acc);
                v_acc = fmaf(wt, smem_vals[w * kHeadDim + d], v_acc);
            }
        }
        if (d == 0) {
            split_scratch[ml_base + (size_t(h) * splits + split) * 2] = mx;
            split_scratch[ml_base + (size_t(h) * splits + split) * 2 + 1] = s_acc;
        }
        split_scratch[acc_base + (size_t(h) * splits + split) * kHeadDim + d] = v_acc;
        if (h + 1 < H) __syncthreads();
    }
}

template <bool HasHadamard = false>
__global__ void relative_attention_combine(Args a, const float *split_scratch, int splits) {
    __shared__ float sums[kMaxSplits], masses[kMaxSplits], maxima[kHeadDim / kWarp];
    __shared__ float fwht_smem[HasHadamard ? kHeadDim : 1];
    const int pos = *a.pos;
    if (pos < 0 || pos >= kWordMax) return;
    const int count = min(pos + 1, a.capacity);
    const int per_split = (count + splits - 1) / splits;
    const int active = (count + per_split - 1) / per_split;
    const int head = blockIdx.x, d = threadIdx.x;
    const float *ml = split_scratch + size_t(head) * splits * 2;
    const float *acc =
        split_scratch + size_t(a.query_heads) * splits * 2 + size_t(head) * splits * kHeadDim;
    const float sink = a.sinks[head];
    const float split_peak = inference::attn_split_max<kHeadDim>(d, active, ml, 2, sums, maxima);
    const float peak = fmaxf(sink, split_peak);
    if (d < active) {
        const float sm = ml[d * 2];
        masses[d] = (peak == -INFINITY || sm == -INFINITY) ? 0.f : expf(sm - peak);
    }
    __syncthreads();
    float sum, value;
    const float l_init = peak == -INFINITY ? 0.f : expf(sink - peak);
    inference::attn_split_sum(active, l_init, masses, sums, acc + d, kHeadDim, sum, value);
    float un_gated = value / sum;
    if constexpr (HasHadamard) {
        un_gated = inference::fwht_block<kHeadDim>(un_gated, fwht_smem) *
                   fwht_sign(a.hadamard_sign_seed, d);
    }
    const int out = head * kHeadDim + d;
    const float gate_logit = a.gates[out];
    const float gate = 1.f / (1.f + expf(-gate_logit));
    const float result = un_gated * gate;
    if (!isfinite(result) || !isfinite(gate_logit) || (d == 0 && !isfinite(sink))) {
        atomicOr(a.status, INFERENCE_CUDA_STATUS_INVALID_STEP_STATE);
    }
    a.out[out] = result;
}

#if __CUDA_ARCH__ >= 800
constexpr float kLog2e = kLog2E;

__device__ __forceinline__ size_t ring_slot_for(int slot0, int distance, int capacity) {
    const int row = slot0 - distance;
    return size_t(row < 0 ? row + capacity : row);
}

__device__ __forceinline__ void load_f32_h2x2(const float *p, uint32_t &lo, uint32_t &hi) {
    float x0, x1, x2, x3;
    if ((uintptr_t(p) & 15u) == 0) {
        const float4 v = *reinterpret_cast<const float4 *>(p);
        x0 = v.x;
        x1 = v.y;
        x2 = v.z;
        x3 = v.w;
    } else {
        x0 = p[0];
        x1 = p[1];
        x2 = p[2];
        x3 = p[3];
    }
    const __half2 h0 = __float22half2_rn(make_float2(x0, x1));
    const __half2 h1 = __float22half2_rn(make_float2(x2, x3));
    lo = *reinterpret_cast<const uint32_t *>(&h0);
    hi = *reinterpret_cast<const uint32_t *>(&h1);
}

template <bool HasBias>
__device__ __forceinline__ void mma_softmax_and_pack_p(
    const Args &a, int head0, int kt, int count, int gr, int tq, bool q_ok, bool a_ok, bool b_ok,
    const float (&sa)[4], const float (&sb)[4], float &ma, float &mb, float &la, float &lb,
    float (&o)[8][4], uint32_t &pb0, uint32_t &pb1) {
    const int qa = 2 * tq, qb = qa + 1;
    const bool ok0 = (kt + gr) < count;
    const bool ok1 = (kt + gr + 8) < count;
    constexpr float kScLog2 = kScale * kLog2e;
    float c0, c1, c2, c3;
    if constexpr (HasBias) {
        float b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f;
        if (kt < a.relative_extent) {
            const float *ra = a_ok ? (a.relative + size_t(head0 + qa) * a.relative_dims) : nullptr;
            const float *rb = b_ok ? (a.relative + size_t(head0 + qb) * a.relative_dims) : nullptr;
            const bool hd0 = ok0 && (kt + gr) < a.relative_extent;
            const bool hd1 = ok1 && (kt + gr + 8) < a.relative_extent;
            for (int l = 0; l < a.relative_dims; ++l) {
                const float *trow = a.table + size_t(l) * a.relative_extent;
                const float t0 = hd0 ? __ldg(trow + kt + gr) : 0.f;
                const float t1 = hd1 ? __ldg(trow + kt + gr + 8) : 0.f;
                if (a_ok) {
                    const float rl = __ldg(ra + l);
                    b0 = fmaf(rl, t0, b0);
                    b2 = fmaf(rl, t1, b2);
                }
                if (b_ok) {
                    const float rl = __ldg(rb + l);
                    b1 = fmaf(rl, t0, b1);
                    b3 = fmaf(rl, t1, b3);
                }
            }
        }
        c0 = (ok0 && a_ok) ? fmaf(sa[0] + sb[0], kScLog2, b0 * kLog2e) : -INFINITY;
        c1 = (ok0 && b_ok) ? fmaf(sa[1] + sb[1], kScLog2, b1 * kLog2e) : -INFINITY;
        c2 = (ok1 && a_ok) ? fmaf(sa[2] + sb[2], kScLog2, b2 * kLog2e) : -INFINITY;
        c3 = (ok1 && b_ok) ? fmaf(sa[3] + sb[3], kScLog2, b3 * kLog2e) : -INFINITY;
    } else {
        c0 = (ok0 && a_ok) ? (sa[0] + sb[0]) * kScLog2 : -INFINITY;
        c1 = (ok0 && b_ok) ? (sa[1] + sb[1]) * kScLog2 : -INFINITY;
        c2 = (ok1 && a_ok) ? (sa[2] + sb[2]) * kScLog2 : -INFINITY;
        c3 = (ok1 && b_ok) ? (sa[3] + sb[3]) * kScLog2 : -INFINITY;
    }

    float mxa = fmax_nan(c0, c2), mxb = fmax_nan(c1, c3);
#pragma unroll
    for (int sh = 4; sh < 32; sh <<= 1) {
        mxa = fmax_nan(mxa, __shfl_xor_sync(0xffffffffu, mxa, sh));
        mxb = fmax_nan(mxb, __shfl_xor_sync(0xffffffffu, mxb, sh));
    }
    if (__ballot_sync(0xffffffffu, !(mxa <= ma) || !(mxb <= mb))) {
        const float mna = fmax_nan(ma, mxa), mnb = fmax_nan(mb, mxb);
        const float ca = (mna == -INFINITY) ? 1.f : exp2f(ma - mna);
        const float cb = (mnb == -INFINITY) ? 1.f : exp2f(mb - mnb);
        ma = mna;
        mb = mnb;
        la *= ca;
        lb *= cb;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            o[j][0] *= ca;
            o[j][1] *= cb;
            o[j][2] *= ca;
            o[j][3] *= cb;
        }
    }
    const float ua = (ma == -INFINITY) ? 0.f : ma;
    const float ub = (mb == -INFINITY) ? 0.f : mb;
    const float p0 = exp2f(c0 - ua), p1 = exp2f(c1 - ub), p2 = exp2f(c2 - ua), p3 = exp2f(c3 - ub);
    la += p0 + p2;
    lb += p1 + p3;

    const __half2 phlo = __float22half2_rn(make_float2(p0, p1));
    const __half2 phhi = __float22half2_rn(make_float2(p2, p3));
    const uint32_t plo = *reinterpret_cast<const uint32_t *>(&phlo);
    const uint32_t phi = *reinterpret_cast<const uint32_t *>(&phhi);
    const int src = tq * 8 + (gr >> 1);
    const uint32_t psel = (gr & 1) ? 0x7632u : 0x5410u;
    const uint32_t alo = __shfl_sync(0xffffffffu, plo, src);
    const uint32_t blo = __shfl_sync(0xffffffffu, plo, src + 4);
    const uint32_t ahi = __shfl_sync(0xffffffffu, phi, src);
    const uint32_t bhi = __shfl_sync(0xffffffffu, phi, src + 4);
    pb0 = q_ok ? __byte_perm(alo, blo, psel) : 0u;
    pb1 = q_ok ? __byte_perm(ahi, bhi, psel) : 0u;
}

template <bool HasBias>
__device__ __forceinline__ void mma_split_ring_loop(
    const Args &a, const Rows &r, int st_begin, int st_end, int gr, int tq, bool q_ok, bool a_ok,
    bool b_ok, const uint32_t (&qf)[8][2], float &ma, float &mb, float &la, float &lb,
    float (&o)[8][4]) {
    const int v_grp = gr >> 1;
    for (int st = st_begin; st < st_end; ++st) {
        const int kt = st * 16;
        const int kmax = r.count - 1 - kt;
        const size_t s0 = ring_slot_for(r.slot, kt + min(gr, kmax), a.capacity);
        const size_t s1 = ring_slot_for(r.slot, kt + min(gr + 8, kmax), a.capacity);

        const int8_t *pk0 = int8_codes_ptr(a.keys, s0, a.kv_heads, r.kv_head) + tq * 4;
        const int8_t *pk1 = int8_codes_ptr(a.keys, s1, a.kv_heads, r.kv_head) + tq * 4;
        uint32_t w0[8], w1[8];
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            w0[kk] = __ldg(reinterpret_cast<const uint32_t *>(pk0 + kk * 16));
            w1[kk] = __ldg(reinterpret_cast<const uint32_t *>(pk1 + kk * 16));
        }
        const uint2 sk0_raw = __ldg(reinterpret_cast<const uint2 *>(
            int8_scales_ptr(a.keys, a.capacity, s0, a.kv_heads, r.kv_head)));
        const uint2 sk1_raw = __ldg(reinterpret_cast<const uint2 *>(
            int8_scales_ptr(a.keys, a.capacity, s1, a.kv_heads, r.kv_head)));
        const __half *sk0 = reinterpret_cast<const __half *>(&sk0_raw);
        const __half *sk1 = reinterpret_cast<const __half *>(&sk1_raw);

        float sa[4] = {0.f, 0.f, 0.f, 0.f};
        float sb[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const __half2 sc0 = __half2half2(sk0[kk >> 1]);
            const __half2 sc1 = __half2half2(sk1[kk >> 1]);
            uint32_t ka[4];
            i8x4_to_h2x2(w0[kk], sc0, ka[0], ka[2]);
            i8x4_to_h2x2(w1[kk], sc1, ka[1], ka[3]);
            mma_16816((kk & 1) ? sb : sa, ka, qf[kk][0], qf[kk][1]);
        }

        // Issue pipelined 16-byte V loads + scales before softmax.
        const size_t vs0 = ring_slot_for(r.slot, kt + min(2 * tq, kmax), a.capacity);
        const size_t vs1 = ring_slot_for(r.slot, kt + min(2 * tq + 1, kmax), a.capacity);
        const size_t vs8 = ring_slot_for(r.slot, kt + min(2 * tq + 8, kmax), a.capacity);
        const size_t vs9 = ring_slot_for(r.slot, kt + min(2 * tq + 9, kmax), a.capacity);
        const uint4 r0 = __ldg(reinterpret_cast<const uint4 *>(
            int8_codes_ptr(a.values, vs0, a.kv_heads, r.kv_head) + gr * 16));
        const uint4 r1 = __ldg(reinterpret_cast<const uint4 *>(
            int8_codes_ptr(a.values, vs1, a.kv_heads, r.kv_head) + gr * 16));
        const uint4 r8 = __ldg(reinterpret_cast<const uint4 *>(
            int8_codes_ptr(a.values, vs8, a.kv_heads, r.kv_head) + gr * 16));
        const uint4 r9 = __ldg(reinterpret_cast<const uint4 *>(
            int8_codes_ptr(a.values, vs9, a.kv_heads, r.kv_head) + gr * 16));
        const __half2 sv01 = __halves2half2(
            __ldg(int8_scales_ptr(a.values, a.capacity, vs0, a.kv_heads, r.kv_head) + v_grp),
            __ldg(int8_scales_ptr(a.values, a.capacity, vs1, a.kv_heads, r.kv_head) + v_grp));
        const __half2 sv89 = __halves2half2(
            __ldg(int8_scales_ptr(a.values, a.capacity, vs8, a.kv_heads, r.kv_head) + v_grp),
            __ldg(int8_scales_ptr(a.values, a.capacity, vs9, a.kv_heads, r.kv_head) + v_grp));

        uint32_t pb0, pb1;
        mma_softmax_and_pack_p<HasBias>(a, r.head, kt, r.count, gr, tq, q_ok, a_ok, b_ok, sa, sb,
                                        ma, mb, la, lb, o, pb0, pb1);

        const uint32_t x0[4] = {r0.x, r0.y, r0.z, r0.w};
        const uint32_t x1[4] = {r1.x, r1.y, r1.z, r1.w};
        const uint32_t x8[4] = {r8.x, r8.y, r8.z, r8.w};
        const uint32_t x9[4] = {r9.x, r9.y, r9.z, r9.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint32_t va[4];
            i8x4_to_h2x2(__byte_perm(x0[i], x1[i], 0x5140u), sv01, va[0], va[1]);
            i8x4_to_h2x2(__byte_perm(x8[i], x9[i], 0x5140u), sv89, va[2], va[3]);
            mma_16816(o[2 * i], va, pb0, pb1);
            i8x4_to_h2x2(__byte_perm(x0[i], x1[i], 0x7362u), sv01, va[0], va[1]);
            i8x4_to_h2x2(__byte_perm(x8[i], x9[i], 0x7362u), sv89, va[2], va[3]);
            mma_16816(o[2 * i + 1], va, pb0, pb1);
        }
    }
}
#endif

template <int H, bool Enabled>
struct QRot {
    __align__(16) float buf[H][kHeadDim];
};

template <int H>
struct QRot<H, false> {};

// Zero-shared-memory Tensor Core mma.sync.m16n8k16 Int8G32 split-K decode kernel (sm_80+).
// Each warp owns one split of 16-key MMA steps and writes its partial directly into split_scratch
// in natural-log domain so relative_attention_combine stays unchanged.
template <int H, bool HasHadamard = false>
__global__ void __launch_bounds__(kSplitThreads, 4)
relative_attention_split_mma(Args a, float * __restrict__ split_scratch, int splits) {
#if __CUDA_ARCH__ >= 800
    __shared__ QRot<H, HasHadamard> q_rot;
    __shared__ Kv0Rot<HasHadamard> kv0_rot;
    const int pos = *a.pos, head0 = blockIdx.x * H, d = threadIdx.x;
    if (pos < 0 || pos >= kWordMax) {
        if (head0 == 0 && blockIdx.y == 0 && d == 0) {
            atomicOr(a.status, INFERENCE_CUDA_STATUS_INVALID_STEP_STATE);
        }
        return;
    }
    const int group = a.query_heads / a.kv_heads;
    const int kv_head = head0 / group;
    const Rows r{head0, kv_head, pos % a.capacity, min(pos + 1, a.capacity)};
    if constexpr (HasHadamard) {
        const int w_loc = d >> 5, l_loc = d & 31;
        if (w_loc < H) {
            float qv[kColumns];
            load_f32_columns(a.q + size_t(head0 + w_loc) * kHeadDim, qv);
            inference::fwht_128_warp_strided(qv, a.hadamard_sign_seed, true);
#pragma unroll
            for (int i = 0; i < kColumns; ++i) {
                q_rot.buf[w_loc][l_loc + i * kWarp] = qv[i];
            }
        }
        if (blockIdx.y == 0 && w_loc < 2) {
            float kv4[kColumns];
            load_f32_columns((w_loc == 0 ? a.k : a.v) + kv_head * kHeadDim, kv4);
            inference::fwht_128_warp_strided(kv4, a.hadamard_sign_seed, true);
#pragma unroll
            for (int i = 0; i < kColumns; ++i) {
                kv0_rot.buf[w_loc][l_loc + i * kWarp] = kv4[i];
            }
        }
        __syncthreads();
        if (blockIdx.y == 0 && head0 % group == 0) {
            store_ring_elem<kKvInt8>(a.keys, a.capacity, size_t(r.slot), a.kv_heads, kv_head, d,
                                     kv0_rot.buf[0][d]);
            store_ring_elem<kKvInt8>(a.values, a.capacity, size_t(r.slot), a.kv_heads, kv_head, d,
                                     kv0_rot.buf[1][d]);
        }
    } else if (blockIdx.y == 0 && head0 % group == 0) {
        const int src = kv_head * kHeadDim + d;
        store_ring_elem<kKvInt8>(a.keys, a.capacity, size_t(r.slot), a.kv_heads, kv_head, d,
                                 a.k[src]);
        store_ring_elem<kKvInt8>(a.values, a.capacity, size_t(r.slot), a.kv_heads, kv_head, d,
                                 a.v[src]);
    }
    const int w = blockIdx.y * kSplitWarps + (d >> 5);
    if (w >= splits) return;

    const int lane = d & 31;
    const int gr = lane >> 2;
    const int tq = lane & 3;
    const int qa = 2 * tq, qb = qa + 1;
    const bool q_ok = gr < H, a_ok = qa < H, b_ok = qb < H;

    const int n_steps = (r.count + 15) >> 4;
    const int per = (n_steps + splits - 1) / splits;
    const int st0 = min(n_steps, w * per);
    const int st1 = min(n_steps, st0 + per);
    float *const ml_base = split_scratch;
    float *const acc_base = split_scratch + size_t(a.query_heads) * splits * 2;
    if (st0 >= st1) {
        if (a_ok) {
            const size_t hw = size_t(head0 + qa) * splits + w;
            float *op = acc_base + hw * kHeadDim + gr * 16;
#pragma unroll
            for (int j = 0; j < 16; ++j) op[j] = 0.f;
            if (gr == 0) {
                ml_base[hw * 2] = -INFINITY;
                ml_base[hw * 2 + 1] = 0.f;
            }
        }
        if (b_ok) {
            const size_t hw = size_t(head0 + qb) * splits + w;
            float *op = acc_base + hw * kHeadDim + gr * 16;
#pragma unroll
            for (int j = 0; j < 16; ++j) op[j] = 0.f;
            if (gr == 0) {
                ml_base[hw * 2] = -INFINITY;
                ml_base[hw * 2 + 1] = 0.f;
            }
        }
        return;
    }

    uint32_t qf[8][2];
    {
        const float *qr = nullptr;
        if constexpr (HasHadamard) {
            qr = q_rot.buf[q_ok ? gr : 0];
        } else {
            qr = a.q + size_t(head0 + (q_ok ? gr : 0)) * kHeadDim;
        }
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            uint32_t lo, hi;
            load_f32_h2x2(qr + kk * 16 + tq * 4, lo, hi);
            qf[kk][0] = q_ok ? lo : 0u;
            qf[kk][1] = q_ok ? hi : 0u;
        }
    }

    float o[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    float ma = -INFINITY, mb = -INFINITY, la = 0.f, lb = 0.f;

    // Step 0 contains distance 0 (staged F32 a.k/a.v), so handle it outside the ring-only hot loop.
    int st_loop = st0;
    if (st0 == 0) {
        const float *k0_src = nullptr;
        const float *v0_src = nullptr;
        if constexpr (HasHadamard) {
            k0_src = kv0_rot.buf[0];
            v0_src = kv0_rot.buf[1];
        } else {
            k0_src = a.k + kv_head * kHeadDim;
            v0_src = a.v + kv_head * kHeadDim;
        }
        const int kmax = r.count - 1;
        const int d0 = min(gr, kmax), d1 = min(gr + 8, kmax);
        const size_t s0 = d0 > 0 ? ring_slot_for(r.slot, d0, a.capacity) : 0;
        const size_t s1 = d1 > 0 ? ring_slot_for(r.slot, d1, a.capacity) : 0;
        const uint2 sk0_raw =
            d0 > 0 ? __ldg(reinterpret_cast<const uint2 *>(
                         int8_scales_ptr(a.keys, a.capacity, s0, a.kv_heads, kv_head)))
                   : make_uint2(0u, 0u);
        const uint2 sk1_raw =
            d1 > 0 ? __ldg(reinterpret_cast<const uint2 *>(
                         int8_scales_ptr(a.keys, a.capacity, s1, a.kv_heads, kv_head)))
                   : make_uint2(0u, 0u);
        const __half *sk0 = reinterpret_cast<const __half *>(&sk0_raw);
        const __half *sk1 = reinterpret_cast<const __half *>(&sk1_raw);
        float sa[4] = {0.f, 0.f, 0.f, 0.f};
        float sb[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            uint32_t ka[4];
            if (d0 == 0) {
                load_f32_h2x2(k0_src + kk * 16 + tq * 4, ka[0], ka[2]);
            } else {
                const uint32_t w0 = __ldg(reinterpret_cast<const uint32_t *>(
                    int8_codes_ptr(a.keys, s0, a.kv_heads, kv_head) + kk * 16 + tq * 4));
                i8x4_to_h2x2(w0, __half2half2(sk0[kk >> 1]), ka[0], ka[2]);
            }
            if (d1 == 0) {
                load_f32_h2x2(k0_src + kk * 16 + tq * 4, ka[1], ka[3]);
            } else {
                const uint32_t w1 = __ldg(reinterpret_cast<const uint32_t *>(
                    int8_codes_ptr(a.keys, s1, a.kv_heads, kv_head) + kk * 16 + tq * 4));
                i8x4_to_h2x2(w1, __half2half2(sk1[kk >> 1]), ka[1], ka[3]);
            }
            mma_16816((kk & 1) ? sb : sa, ka, qf[kk][0], qf[kk][1]);
        }

        uint32_t pb0, pb1;
        mma_softmax_and_pack_p<true>(a, head0, 0, r.count, gr, tq, q_ok, a_ok, b_ok, sa, sb, ma,
                                     mb, la, lb, o, pb0, pb1);

        const int vd0 = min(2 * tq, kmax), vd1 = min(2 * tq + 1, kmax);
        const int vd8 = min(2 * tq + 8, kmax), vd9 = min(2 * tq + 9, kmax);
        const int v_grp = gr >> 1;
        auto load_v_pair = [&](int vd, int off, float &x0, float &x1) {
            if (vd == 0) {
                const float *vp = v0_src + gr * 16 + off;
                x0 = vp[0];
                x1 = vp[1];
            } else {
                const size_t slot = ring_slot_for(r.slot, vd, a.capacity);
                const int8_t *cp =
                    int8_codes_ptr(a.values, slot, a.kv_heads, kv_head) + gr * 16 + off;
                const float sv = __half2float(__ldg(
                    int8_scales_ptr(a.values, a.capacity, slot, a.kv_heads, kv_head) + v_grp));
                x0 = float(__ldg(cp)) * sv;
                x1 = float(__ldg(cp + 1)) * sv;
            }
        };
        for (int j = 0; j < 8; ++j) {
            float a0, a1, b0, b1, c0, c1, d0v, d1v;
            load_v_pair(vd0, 2 * j, a0, a1);
            load_v_pair(vd1, 2 * j, b0, b1);
            load_v_pair(vd8, 2 * j, c0, c1);
            load_v_pair(vd9, 2 * j, d0v, d1v);
            const __half2 h0 = __float22half2_rn(make_float2(a0, b0));
            const __half2 h1 = __float22half2_rn(make_float2(a1, b1));
            const __half2 h2 = __float22half2_rn(make_float2(c0, d0v));
            const __half2 h3 = __float22half2_rn(make_float2(c1, d1v));
            const uint32_t va[4] = {*reinterpret_cast<const uint32_t *>(&h0),
                                    *reinterpret_cast<const uint32_t *>(&h1),
                                    *reinterpret_cast<const uint32_t *>(&h2),
                                    *reinterpret_cast<const uint32_t *>(&h3)};
            mma_16816(o[j], va, pb0, pb1);
        }
        st_loop = 1;
    }

    if (st_loop < st1) {
        if (st_loop * 16 < a.relative_extent) {
            mma_split_ring_loop<true>(a, r, st_loop, st1, gr, tq, q_ok, a_ok, b_ok, qf, ma, mb, la,
                                      lb, o);
        } else {
            mma_split_ring_loop<false>(a, r, st_loop, st1, gr, tq, q_ok, a_ok, b_ok, qf, ma, mb,
                                       la, lb, o);
        }
    }

#pragma unroll
    for (int sh = 4; sh < 32; sh <<= 1) {
        la += __shfl_xor_sync(0xffffffffu, la, sh);
        lb += __shfl_xor_sync(0xffffffffu, lb, sh);
    }

    const float ma_nat = (ma == -INFINITY) ? -INFINITY : ma * kLn2;
    const float mb_nat = (mb == -INFINITY) ? -INFINITY : mb * kLn2;
    if (a_ok) {
        const size_t hw = size_t(head0 + qa) * splits + w;
        float *op = acc_base + hw * kHeadDim + gr * 16;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            op[2 * j] = o[j][0];
            op[2 * j + 1] = o[j][2];
        }
        if (gr == 0) {
            ml_base[hw * 2] = ma_nat;
            ml_base[hw * 2 + 1] = la;
        }
    }
    if (b_ok) {
        const size_t hw = size_t(head0 + qb) * splits + w;
        float *op = acc_base + hw * kHeadDim + gr * 16;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            op[2 * j] = o[j][1];
            op[2 * j + 1] = o[j][3];
        }
        if (gr == 0) {
            ml_base[hw * 2] = mb_nat;
            ml_base[hw * 2 + 1] = lb;
        }
    }
#else
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) {
        atomicOr(a.status, INFERENCE_CUDA_STATUS_INVALID_STEP_STATE);
    }
#endif
}

template <int H, bool HasHadamard = false>
bool tensor_core_split_mma() {
    cudaFuncAttributes attr{};
    if (cudaFuncGetAttributes(&attr, relative_attention_split_mma<H, HasHadamard>) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return attr.ptxVersion >= 80;
}

template <int Fmt, bool HasHadamard>
void launch_split_format(const Args &a, float *split_scratch, int splits, cudaStream_t s,
                         Failure &failure) {
    const int heads = block_heads(a.query_heads / a.kv_heads);
    if constexpr (Fmt == kKvInt8) {
        const bool aligned16 = ((uintptr_t(a.keys) | uintptr_t(a.values)) & 15u) == 0;
        const bool use_mma =
            aligned16 &&
            (heads == 4   ? tensor_core_split_mma<4, HasHadamard>()
             : heads == 3 ? tensor_core_split_mma<3, HasHadamard>()
             : heads == 2 ? tensor_core_split_mma<2, HasHadamard>()
                          : tensor_core_split_mma<1, HasHadamard>());
        if (use_mma) {
            const dim3 grid(a.query_heads / heads, (splits + kSplitWarps - 1) / kSplitWarps);
            switch (heads) {
                case 4:
                    relative_attention_split_mma<4, HasHadamard><<<grid, kSplitThreads, 0, s>>>(
                        a, split_scratch, splits);
                    break;
                case 3:
                    relative_attention_split_mma<3, HasHadamard><<<grid, kSplitThreads, 0, s>>>(
                        a, split_scratch, splits);
                    break;
                case 2:
                    relative_attention_split_mma<2, HasHadamard><<<grid, kSplitThreads, 0, s>>>(
                        a, split_scratch, splits);
                    break;
                default:
                    relative_attention_split_mma<1, HasHadamard><<<grid, kSplitThreads, 0, s>>>(
                        a, split_scratch, splits);
                    break;
            }
            failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
            if (failure.err == cudaSuccess) {
                relative_attention_combine<HasHadamard><<<a.query_heads, kHeadDim, 0, s>>>(
                    a, split_scratch, splits);
                failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
            }
            return;
        }
    }
    const dim3 grid(a.query_heads / heads, splits);
    switch (heads) {
        case 4:
            relative_attention_split<4, Fmt, HasHadamard><<<grid, kSplitThreads, 0, s>>>(
                a, split_scratch, splits);
            break;
        case 3:
            relative_attention_split<3, Fmt, HasHadamard><<<grid, kSplitThreads, 0, s>>>(
                a, split_scratch, splits);
            break;
        case 2:
            relative_attention_split<2, Fmt, HasHadamard><<<grid, kSplitThreads, 0, s>>>(
                a, split_scratch, splits);
            break;
        default:
            relative_attention_split<1, Fmt, HasHadamard><<<grid, kSplitThreads, 0, s>>>(
                a, split_scratch, splits);
            break;
    }
    failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
    if (failure.err == cudaSuccess) {
        relative_attention_combine<HasHadamard><<<a.query_heads, kHeadDim, 0, s>>>(
            a, split_scratch, splits);
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
    }
}

inline bool rel_tile_v2_enabled() {
    static const bool enabled = fifi_cuda_env::parse_default_off_named(
        "FIFI_CUDA_REL_TILE_V2", std::getenv("FIFI_CUDA_REL_TILE_V2"));
    return enabled;
}

template <int Fmt, bool FastV2, bool HasHadamard>
void launch_tile_tc(const Args &a, int first, int count, int input_stride, int query_stride,
                    int side_stride, int tile_heads, cudaStream_t s, Failure &failure) {
    const dim3 grid(a.query_heads / tile_heads, (count + kTileQueries - 1) / kTileQueries);
    const bool use_tc = tile_heads == 3   ? tensor_core_tile<3, Fmt, FastV2, HasHadamard>()
                        : tile_heads == 2 ? tensor_core_tile<2, Fmt, FastV2, HasHadamard>()
                                          : tensor_core_tile<1, Fmt, FastV2, HasHadamard>();
    if (use_tc) {
        switch (tile_heads) {
            case 3:
                snapshot_tile<3, Fmt, FastV2, HasHadamard>
                    <<<grid, 3 * kHeadWarps * kWarp, 0, s>>>(
                        a, first, count, input_stride, query_stride, side_stride);
                break;
            case 2:
                snapshot_tile<2, Fmt, FastV2, HasHadamard>
                    <<<grid, 2 * kHeadWarps * kWarp, 0, s>>>(
                        a, first, count, input_stride, query_stride, side_stride);
                break;
            default:
                snapshot_tile<1, Fmt, FastV2, HasHadamard>
                    <<<grid, kHeadWarps * kWarp, 0, s>>>(
                        a, first, count, input_stride, query_stride, side_stride);
                break;
        }
    } else {
        const int heads = block_heads(a.query_heads / a.kv_heads);
        const dim3 fgrid(a.query_heads / heads, count);
        switch (heads) {
            case 4: snapshot_queries<4, Fmt, HasHadamard><<<fgrid, kThreads, 0, s>>>(
                        a, first, input_stride, query_stride, side_stride); break;
            case 3: snapshot_queries<3, Fmt, HasHadamard><<<fgrid, kThreads, 0, s>>>(
                        a, first, input_stride, query_stride, side_stride); break;
            case 2: snapshot_queries<2, Fmt, HasHadamard><<<fgrid, kThreads, 0, s>>>(
                        a, first, input_stride, query_stride, side_stride); break;
            default: snapshot_queries<1, Fmt, HasHadamard><<<fgrid, kThreads, 0, s>>>(
                        a, first, input_stride, query_stride, side_stride); break;
        }
    }
    failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
    if (failure.err == cudaSuccess) {
        // The stream, not CTA ordering, separates all snapshot reads from writes.
        snapshot_commit<Fmt, HasHadamard><<<std::min(count, a.capacity), kThreads, 0, s>>>(
            a, first, count, input_stride);
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
    }
}

template <int Fmt, bool HasHadamard>
void launch_tile_format(const Args &a, int first, int count, int input_stride, int query_stride,
                        int side_stride, cudaStream_t s, Failure &failure) {
    const int tile_heads = tile_block_heads(a.query_heads / a.kv_heads);
    if (rel_tile_v2_enabled()) {
        launch_tile_tc<Fmt, true, HasHadamard>(a, first, count, input_stride, query_stride,
                                               side_stride, tile_heads, s, failure);
    } else {
        launch_tile_tc<Fmt, false, HasHadamard>(a, first, count, input_stride, query_stride,
                                                side_stride, tile_heads, s, failure);
    }
}

template <bool HasHadamard>
void dispatch_attention(const Args &a, cudaStream_t s) {
    switch (a.kv_format) {
        case kKvF32: relative_attention<kKvF32, HasHadamard><<<a.query_heads, kThreads, 0, s>>>(a); break;
        case kKvF16: relative_attention<kKvF16, HasHadamard><<<a.query_heads, kThreads, 0, s>>>(a); break;
        default: relative_attention<kKvInt8, HasHadamard><<<a.query_heads, kThreads, 0, s>>>(a); break;
    }
}

template <bool HasHadamard>
void dispatch_split(const Args &a, float *split_scratch, int splits, cudaStream_t s,
                    Failure &failure) {
    switch (a.kv_format) {
        case kKvF32: launch_split_format<kKvF32, HasHadamard>(a, split_scratch, splits, s, failure); break;
        case kKvF16: launch_split_format<kKvF16, HasHadamard>(a, split_scratch, splits, s, failure); break;
        default: launch_split_format<kKvInt8, HasHadamard>(a, split_scratch, splits, s, failure); break;
    }
}

template <bool HasHadamard>
void dispatch_tile(const Args &a, int first, int count, int input_stride, int query_stride,
                   int side_stride, cudaStream_t s, Failure &failure) {
    switch (a.kv_format) {
        case kKvF32:
            launch_tile_format<kKvF32, HasHadamard>(a, first, count, input_stride, query_stride,
                                                    side_stride, s, failure);
            break;
        case kKvF16:
            launch_tile_format<kKvF16, HasHadamard>(a, first, count, input_stride, query_stride,
                                                    side_stride, s, failure);
            break;
        default:
            launch_tile_format<kKvInt8, HasHadamard>(a, first, count, input_stride, query_stride,
                                                     side_stride, s, failure);
            break;
    }
}

bool valid(const inference_cuda_relative_attention_args &a) {
    if (a.kv_heads < 1 || a.query_heads < a.kv_heads || a.query_heads > kMaxHeads ||
        a.query_heads % a.kv_heads != 0 || a.relative_dims < 1 || a.relative_dims > kWarp ||
        a.relative_extent < 1 || a.relative_extent > kWordMax ||
        a.capacity < 1 || a.capacity > kWordMax ||
        (a.kv_format != kKvF32 && a.kv_format != kKvF16 && a.kv_format != kKvInt8)) {
        return false;
    }
    const void *ranges[] = {a.out, a.keys, a.values, a.status, a.q, a.k,
                            a.v, a.relative, a.table, a.sinks, a.gates, a.pos};
    for (const void *p : ranges) {
        if (p == nullptr || uintptr_t(p) % 4 != 0) return false;
    }
    return true;
}

}  // namespace

extern "C" int inference_cuda_relative_attention_clip_queries(
    float *side, const float *scales, uint32_t *status, int rows, int heads,
    int dims, int gap, float q_limit, float rel_limit, int first, int log_floor,
    float log_alpha, void *stream, int *out_stage) {
    report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
    if (side == nullptr || scales == nullptr || status == nullptr || stream == nullptr ||
        (uintptr_t(side) | uintptr_t(scales) | uintptr_t(status)) % 4 != 0 ||
        rows < 1 || rows > 512 || heads < 1 || heads > kMaxHeads || dims < 1 || dims > kWarp ||
        gap < 0 ||
        !std::isfinite(q_limit) || q_limit <= 0.f || !std::isfinite(rel_limit) || rel_limit <= 0.f ||
        first < 0 || first > kWordMax - rows ||
        (log_floor > 0 && (!std::isfinite(log_alpha) || log_alpha < 0.f))) {
        return INFERENCE_CUDA_INVALID_ARGUMENT;
    }
    clip_prefill_queries<<<dim3(2 * heads, rows), kHeadDim, 0, (cudaStream_t)stream>>>(
        side, scales, status, heads, dims, gap, q_limit, rel_limit, first, log_floor, log_alpha);
    Failure failure;
    failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
    report_stage(out_stage, failure.stage);
    return (int)failure.err;
}

extern "C" int inference_cuda_relative_attention_launch(
    const inference_cuda_relative_attention_args *in, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (in == nullptr || stream == nullptr || !valid(*in)) return INFERENCE_CUDA_INVALID_ARGUMENT;
        Failure failure;
        const auto s = (cudaStream_t)stream;
        if (in->hadamard_sign_seed != inference::kHadamardSkipSeed) {
            dispatch_attention<true>(*in, s);
        } else {
            dispatch_attention<false>(*in, s);
        }
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_relative_attention_split_launch(
    const inference_cuda_relative_attention_args *in, float *split_scratch, int splits,
    void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (in == nullptr || stream == nullptr || split_scratch == nullptr ||
            uintptr_t(split_scratch) % 4 != 0 || splits < 2 || splits > kMaxSplits || !valid(*in)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        Failure failure;
        const auto s = (cudaStream_t)stream;
        if (in->hadamard_sign_seed != inference::kHadamardSkipSeed) {
            dispatch_split<true>(*in, split_scratch, splits, s, failure);
        } else {
            dispatch_split<false>(*in, split_scratch, splits, s, failure);
        }
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_relative_attention_tile_launch(
    const Args *in, int first, int count, int input_stride, int query_stride,
    int side_stride, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (in == nullptr || stream == nullptr || !valid(*in) ||
            count < 2 || count > snapshot::kLimit || !snapshot::valid_interval(first, count)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const int channels = in->query_heads * kHeadDim;
        auto valid_stride = [](int stride, int width) {
            return stride == 0 || (stride >= width && stride <= snapshot::kMaxStride);
        };
        if (!valid_stride(input_stride, in->kv_heads * kHeadDim) ||
            !valid_stride(query_stride, channels) || !valid_stride(side_stride, channels)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        Failure failure;
        const auto s = (cudaStream_t)stream;
        if (in->hadamard_sign_seed != inference::kHadamardSkipSeed) {
            dispatch_tile<true>(*in, first, count, input_stride, query_stride, side_stride, s,
                                failure);
        } else {
            dispatch_tile<false>(*in, first, count, input_stride, query_stride, side_stride, s,
                                 failure);
        }
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}
