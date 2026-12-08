// The block indexer of Qwen3.8 Flash-Next QSA attention (see resident/qsa_index.h for the
// formulas and the argument contract). index enqueues three kernels: the normalized and rotated
// queries, the pooled keys of the blocks the chunk completes, then the raw-key ring of the open
// block (after the keys, which read the ring). score enqueues one, a grid row per token. Plain
// f32 arithmetic in the host's expression order where it is a fixed order (the pooling);
// reductions are warp trees.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <stddef.h>
#include <stdint.h>

#include "abi.h"
#include "device.h"
#include "resident/qsa_index.h"

namespace {

constexpr int kMaxM = 32768;
constexpr int kMaxHeads = 64;
constexpr int kMaxDim = 1024;
constexpr int kMaxQueryFloats = 8192;
constexpr int kMaxRatio = 64;
constexpr int kMaxCapBlocks = 1 << 24;
constexpr int kStatusBits = 4;  // INFERENCE_CUDA_STATUS_INVALID_STEP_STATE of step_params.h
constexpr int kScoreThreads = 256;
constexpr int kScoreWarps = kScoreThreads / 32;
constexpr int kMaxScoreBlocks = 1024;
constexpr int kInt8Group = 32;
constexpr int kMaxRegGroups = 8;  // dim <= 256 register-cached path

size_t int8g32_block_bytes(int dim) {
    return (size_t)dim + (size_t)(dim / kInt8Group) * sizeof(unsigned short);
}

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

/* Every written span apart from every other span (written or read). */
bool disjoint(const Span *written, int nw, const Span *read, int nr) {
    for (int i = 0; i < nw; ++i) {
        for (int j = i + 1; j < nw; ++j) {
            if (!apart(written[i], written[j])) return false;
        }
        for (int j = 0; j < nr; ++j) {
            if (!apart(written[i], read[j])) return false;
        }
    }
    return true;
}

bool shape_ok(int heads, int dim, int ratio, int cap_blocks) {
    return heads >= 1 && heads <= kMaxHeads && dim >= 32 && dim <= kMaxDim && dim % 32 == 0 &&
           heads * dim <= kMaxQueryFloats && ratio >= 1 && ratio <= kMaxRatio &&
           cap_blocks >= 1 && cap_blocks <= kMaxCapBlocks;
}

bool valid_index_with_format(const inference_cuda_qsa_index_args &a, void *stream, bool int8g32) {
    if (stream == NULL || a.proj == NULL || a.q_norm == NULL || a.k_norm == NULL ||
        a.queries == NULL || a.ring == NULL || a.keys == NULL) {
        return false;
    }
    if (a.m < 1 || a.m > kMaxM || !shape_ok(a.heads, a.dim, a.ratio, a.cap_blocks) ||
        a.rotary_dim < 2 || a.rotary_dim > a.dim || a.rotary_dim % 2 != 0 || a.col_off < 0 ||
        (long long)a.ld < (long long)a.col_off + (long long)(a.heads + 1) * a.dim ||
        !std::isfinite(a.theta) || !(a.theta > 0.0f) || !std::isfinite(a.eps) || !(a.eps >= 0.0f)) {
        return false;
    }
    const void *ptrs[] = {a.proj, a.q_norm, a.k_norm, a.queries, a.ring,
                          a.keys, a.pos,    a.status, a.inv_freq};
    for (const void *p : ptrs) {
        if (p != NULL && !aligned(p, 4)) return false;
    }
    const size_t f = sizeof(float), m = (size_t)a.m, dim = (size_t)a.dim;
    const size_t key_block_bytes = int8g32 ? int8g32_block_bytes(a.dim) : dim * f;
    const size_t row = (size_t)a.col_off + (size_t)(a.heads + 1) * dim;
    const Span written[] = {{a.queries, m * a.heads * dim * f},
                            {a.ring, (size_t)a.ratio * dim * f},
                            {a.keys, (size_t)a.cap_blocks * key_block_bytes},
                            {a.status, f}};
    const Span read[] = {{a.proj, ((m - 1) * (size_t)a.ld + row) * f},
                         {a.q_norm, dim * f},
                         {a.k_norm, dim * f},
                         {a.pos, f},
                         {a.inv_freq, (size_t)(a.rotary_dim / 2) * f}};
    return disjoint(written, 4, read, 5);
}

bool valid_index(const inference_cuda_qsa_index_args &a, void *stream) {
    return valid_index_with_format(a, stream, false);
}

bool valid_score_with_format(const inference_cuda_qsa_score_args &a, void *stream, bool int8g32) {
    if (stream == NULL || a.queries == NULL || a.keys == NULL || a.scores == NULL ||
        a.m < 1 || a.m > kMaxM || !shape_ok(a.heads, a.dim, a.ratio, a.cap_blocks)) {
        return false;
    }
    const void *ptrs[] = {a.queries, a.keys, a.scores, a.pos, a.status};
    for (const void *p : ptrs) {
        if (p != NULL && !aligned(p, 4)) return false;
    }
    const size_t f = sizeof(float), m = (size_t)a.m, dim = (size_t)a.dim;
    const size_t key_block_bytes = int8g32 ? int8g32_block_bytes(a.dim) : dim * f;
    const Span written[] = {{a.scores, m * a.cap_blocks * f}, {a.status, f}};
    const Span read[] = {{a.queries, m * a.heads * dim * f},
                         {a.keys, (size_t)a.cap_blocks * key_block_bytes},
                         {a.pos, f}};
    return disjoint(written, 2, read, 3);
}

bool valid_score(const inference_cuda_qsa_score_args &a, void *stream) {
    return valid_score_with_format(a, stream, false);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// NaN-propagating max matching resident/kv8_append.cu so NaN poison survives quantization.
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

__device__ __forceinline__ unsigned short quant_scale(float d) {
    return __half_as_ushort(__float2half_rn(d));
}

__device__ __forceinline__ int quant_code(float x, float s) {
    if (s == 0.0f) {
        return 0;
    }
    return max(-127, min(127, __float2int_rn(__fdiv_rn(x, s))));
}

/* The block sum for blockDim.x a multiple of 32 (at most 1024), returned to every thread. */
__device__ float block_sum(float v) {
    __shared__ float part[32];
    v = warp_sum(v);
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    __syncthreads();
    if (lane == 0) part[warp] = v;
    __syncthreads();
    v = lane < (int)blockDim.x / 32 ? part[lane] : 0.0f;
    return warp_sum(v);
}

/* The position of token 0, and whether `first + m` fits the cache (the 64-bit guard). */
__device__ __forceinline__ bool position(const int *pos, int pos0, int m, int ratio, int cap,
                                         long long *first) {
    *first = pos != NULL ? (long long)*pos : (long long)pos0;
    return *first >= 0 && *first + m <= (long long)cap * ratio;
}

/* rms0 of the block's row value `v` (one value per thread), staged in `x`, then the rotation
 * at position `at`. Returns this thread's output. Every thread of the block calls it. */
__device__ float norm_rope(float v, const float *w, float eps, int rotary_dim, float theta,
                           const float *inv_freq, long long at, float *x) {
    const int d = threadIdx.x, dim = blockDim.x;
    const float mean = block_sum(v * v) / (float)dim;
    x[d] = v * (1.0f + w[d]) / sqrtf(mean + eps);
    __syncthreads();
    float out = x[d];
    const int half = rotary_dim / 2;
    if (d < rotary_dim) {
        const int i = d % half;
        const double angle =
            inv_freq != NULL
                ? (double)at * (double)inv_freq[i]
                : (double)at / pow((double)theta, (double)(2 * i) / (double)rotary_dim);
        double sn_d, cs_d;
        sincos(angle, &sn_d, &cs_d);
        const float sn = (float)sn_d;
        const float cs = (float)cs_d;
        out = d < half ? x[d] * cs - x[d + half] * sn : x[d] * cs + x[d - half] * sn;
    }
    return out;
}

struct IndexArgs {
    const float *proj, *q_norm, *k_norm;
    float *queries, *ring, *keys;
    const int *pos;
    int *status;
    const float *inv_freq;
    int m, ld, col_off, heads, dim, rotary_dim, ratio, cap_blocks, pos0;
    float theta, eps;
};

// One block per (head, token), dim threads.
__global__ void __launch_bounds__(kMaxDim) qsa_query_k(IndexArgs a) {
    __shared__ float x[kMaxDim];
    const int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    long long first;
    float *out = a.queries + ((size_t)t * a.heads + h) * a.dim;
    if (!position(a.pos, a.pos0, a.m, a.ratio, a.cap_blocks, &first)) {
        if (a.status != NULL && h == 0 && t == 0 && d == 0) atomicOr(a.status, kStatusBits);
        out[d] = __int_as_float(0x7fc00000);
        return;
    }
    const float v = a.proj[(size_t)t * a.ld + a.col_off + (size_t)h * a.dim + d];
    out[d] = norm_rope(v, a.q_norm, a.eps, a.rotary_dim, a.theta, a.inv_freq, first + t, x);
}

// One block per candidate block b = first / ratio + blockIdx.x, dim threads; the blocks the
// chunk does not complete return at once.
__global__ void __launch_bounds__(kMaxDim) qsa_key_k(IndexArgs a) {
    __shared__ float x[kMaxDim];
    const int d = threadIdx.x;
    long long first;
    if (!position(a.pos, a.pos0, a.m, a.ratio, a.cap_blocks, &first)) return;
    const long long b = first / a.ratio + blockIdx.x;
    if ((b + 1) * a.ratio > first + a.m) return;
    const int key_col = a.col_off + a.heads * a.dim + d;
    float pooled = 0.0f;
    for (int r = 0; r < a.ratio; ++r) {
        const long long p = b * a.ratio + r;
        const float raw = p >= first ? a.proj[(size_t)(p - first) * a.ld + key_col]
                                     : a.ring[(size_t)(p % a.ratio) * a.dim + d];
        pooled += raw / (float)a.ratio;
    }
    a.keys[(size_t)b * a.dim + d] =
        norm_rope(pooled, a.k_norm, a.eps, a.rotary_dim, a.theta, a.inv_freq, b * a.ratio, x);
}

// Direct Int8G32 key quantization per completed block (one 32-thread warp = one 32-value group).
// Record layout for block b: signed char codes[dim] followed by unsigned short scales[dim / 32].
__global__ void __launch_bounds__(kMaxDim) qsa_key_int8g32_k(IndexArgs a) {
    __shared__ float x[kMaxDim];
    const int d = threadIdx.x;
    long long first;
    if (!position(a.pos, a.pos0, a.m, a.ratio, a.cap_blocks, &first)) return;
    const long long b = first / a.ratio + blockIdx.x;
    if ((b + 1) * a.ratio > first + a.m) return;
    const int key_col = a.col_off + a.heads * a.dim + d;
    float pooled = 0.0f;
    for (int r = 0; r < a.ratio; ++r) {
        const long long p = b * a.ratio + r;
        const float raw = p >= first ? a.proj[(size_t)(p - first) * a.ld + key_col]
                                     : a.ring[(size_t)(p % a.ratio) * a.dim + d];
        pooled += raw / (float)a.ratio;
    }
    const float val =
        norm_rope(pooled, a.k_norm, a.eps, a.rotary_dim, a.theta, a.inv_freq, b * a.ratio, x);
    const float amax = warp_max_a(fabsf(val));
    const unsigned short s_bits = quant_scale(amax / 127.0f);
    const float s_stored = __half2float(__ushort_as_half(s_bits));
    const signed char code = (signed char)quant_code(val, s_stored);

    const size_t stride = (size_t)a.dim + (size_t)(a.dim / kInt8Group) * sizeof(unsigned short);
    unsigned char *rec = reinterpret_cast<unsigned char *>(a.keys) + (size_t)b * stride;
    reinterpret_cast<signed char *>(rec)[d] = code;
    if ((d & 31) == 0) {
        reinterpret_cast<unsigned short *>(rec + a.dim)[d >> 5] = s_bits;
    }
}

// One block of dim threads: the raw keys of the last min(m, ratio) positions into the ring.
__global__ void __launch_bounds__(kMaxDim) qsa_ring_k(IndexArgs a) {
    const int d = threadIdx.x;
    long long first;
    if (!position(a.pos, a.pos0, a.m, a.ratio, a.cap_blocks, &first)) return;
    const int key_col = a.col_off + a.heads * a.dim + d;
    const int lo = a.m > a.ratio ? a.m - a.ratio : 0;
    for (int t = lo; t < a.m; ++t) {
        a.ring[(size_t)((first + t) % a.ratio) * a.dim + d] = a.proj[(size_t)t * a.ld + key_col];
    }
}

struct ScoreArgs {
    const float *queries, *keys;
    float *scores;
    const int *pos;
    int *status;
    int heads, dim, ratio, cap_blocks, pos0, m;
};

// Grid row y is token y. Warps stride over its completed blocks; each warp scores one block per
// trip. A grid block with no completed block to score leaves before loading the queries.
__global__ void __launch_bounds__(kScoreThreads) qsa_score_k(ScoreArgs a) {
    __shared__ float q[kMaxQueryFloats];
    long long first;
    if (!position(a.pos, a.pos0, a.m, a.ratio, a.cap_blocks, &first)) {
        if (a.status != NULL && blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) {
            atomicOr(a.status, kStatusBits);
        }
        return;
    }
    const int dim = a.dim;
    const long long blocks = (first + blockIdx.y + 1) / a.ratio;
    if ((long long)blockIdx.x * kScoreWarps >= blocks) return;
    const float *queries = a.queries + (size_t)blockIdx.y * a.heads * dim;
    float *scores = a.scores + (size_t)blockIdx.y * a.cap_blocks;
    for (int i = threadIdx.x; i < a.heads * dim; i += blockDim.x) q[i] = queries[i];
    __syncthreads();
    const int lane = threadIdx.x % 32;
    const long long stride = (long long)gridDim.x * kScoreWarps;
    for (long long b = (long long)blockIdx.x * kScoreWarps + threadIdx.x / 32; b < blocks;
         b += stride) {
        const float *k = a.keys + (size_t)b * dim;
        float total = 0.0f;
        for (int h = 0; h < a.heads; ++h) {
            float dot = 0.0f;
            for (int j = lane; j < dim; j += 32) dot += q[h * dim + j] * k[j];
            dot = warp_sum(dot);
            // fmaxf takes the number over a NaN, as the host's f64::max does.
            total += fmaxf(dot, 0.0f);
        }
        if (lane == 0) scores[b] = total;
    }
}

// Fused Int8G32 dequantize-and-score kernel: reads each block's packed [codes | scales] once
// directly from device memory without materializing an f32 key workspace. Dynamic shared memory
// sizes `q` to `heads * dim` floats (2 KiB for 4x128 instead of 32 KiB) to maximize occupancy.
// For dim == 128 (rec_bytes = 136, always 4-byte aligned), each warp fetches all 128 codes in one
// 128-byte coalesced uint32_t load and loads queries as 16-byte aligned float4 vectors.
__global__ void __launch_bounds__(kScoreThreads) qsa_score_int8g32_k(ScoreArgs a) {
    extern __shared__ float q[];
    long long first;
    if (!position(a.pos, a.pos0, a.m, a.ratio, a.cap_blocks, &first)) {
        if (a.status != NULL && blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) {
            atomicOr(a.status, kStatusBits);
        }
        return;
    }
    const int dim = a.dim;
    const int groups = dim / kInt8Group;
    const long long blocks = (first + blockIdx.y + 1) / a.ratio;
    if ((long long)blockIdx.x * kScoreWarps >= blocks) return;
    const float *queries = a.queries + (size_t)blockIdx.y * a.heads * dim;
    float *scores = a.scores + (size_t)blockIdx.y * a.cap_blocks;
    for (int i = threadIdx.x; i < a.heads * dim; i += blockDim.x) q[i] = queries[i];
    __syncthreads();
    const int lane = threadIdx.x % 32;
    const long long stride_blocks = (long long)gridDim.x * kScoreWarps;
    const size_t rec_bytes = (size_t)dim + (size_t)groups * sizeof(unsigned short);
    const unsigned char *base = reinterpret_cast<const unsigned char *>(a.keys);
    if (dim == 128) {
        const int g = lane >> 3;
        for (long long b = (long long)blockIdx.x * kScoreWarps + threadIdx.x / 32; b < blocks;
             b += stride_blocks) {
            const unsigned char *rec = base + (size_t)b * rec_bytes;
            const uint32_t packed = __ldg(reinterpret_cast<const uint32_t *>(rec) + lane);
            const float s =
                __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short *>(rec + 128) + g)));
            const float k0 = (float)(signed char)(packed & 0xffu) * s;
            const float k1 = (float)(signed char)((packed >> 8) & 0xffu) * s;
            const float k2 = (float)(signed char)((packed >> 16) & 0xffu) * s;
            const float k3 = (float)(signed char)((packed >> 24) & 0xffu) * s;
            float total = 0.0f;
            for (int h = 0; h < a.heads; ++h) {
                const float4 q4 = reinterpret_cast<const float4 *>(q + h * 128)[lane];
                float dot = q4.x * k0 + q4.y * k1 + q4.z * k2 + q4.w * k3;
                dot = warp_sum(dot);
                total += fmaxf(dot, 0.0f);
            }
            if (lane == 0) scores[b] = total;
        }
        return;
    }
    for (long long b = (long long)blockIdx.x * kScoreWarps + threadIdx.x / 32; b < blocks;
         b += stride_blocks) {
        const unsigned char *rec = base + (size_t)b * rec_bytes;
        const signed char *codes = reinterpret_cast<const signed char *>(rec);
        const unsigned short *scales = reinterpret_cast<const unsigned short *>(rec + dim);
        float total = 0.0f;
        if (groups <= kMaxRegGroups) {
            float kd[kMaxRegGroups];
#pragma unroll
            for (int g = 0; g < kMaxRegGroups; ++g) {
                if (g < groups) {
                    const float s = __half2float(__ushort_as_half(scales[g]));
                    kd[g] = (float)codes[g * kInt8Group + lane] * s;
                }
            }
            for (int h = 0; h < a.heads; ++h) {
                const float *qh = q + h * dim;
                float dot = 0.0f;
#pragma unroll
                for (int g = 0; g < kMaxRegGroups; ++g) {
                    if (g < groups) {
                        dot += qh[g * kInt8Group + lane] * kd[g];
                    }
                }
                dot = warp_sum(dot);
                total += fmaxf(dot, 0.0f);
            }
        } else {
            for (int h = 0; h < a.heads; ++h) {
                const float *qh = q + h * dim;
                float dot = 0.0f;
                for (int g = 0; g < groups; ++g) {
                    const float s = __half2float(__ushort_as_half(scales[g]));
                    const float kv = (float)codes[g * kInt8Group + lane] * s;
                    dot += qh[g * kInt8Group + lane] * kv;
                }
                dot = warp_sum(dot);
                total += fmaxf(dot, 0.0f);
            }
        }
        if (lane == 0) scores[b] = total;
    }
}

IndexArgs to_args(const inference_cuda_qsa_index_args &a) {
    return IndexArgs{(const float *)a.proj,   (const float *)a.q_norm, (const float *)a.k_norm,
                     (float *)a.queries,      (float *)a.ring,         (float *)a.keys,
                     (const int *)a.pos,      (int *)a.status,         (const float *)a.inv_freq,
                     a.m,                     a.ld,                    a.col_off,
                     a.heads,                 a.dim,                   a.rotary_dim,
                     a.ratio,                 a.cap_blocks,            a.pos0,
                     a.theta,                 a.eps};
}

}  // namespace

extern "C" int inference_cuda_qsa_index_launch(const inference_cuda_qsa_index_args *args,
                                               void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (args == NULL || !valid_index(*args, stream)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const IndexArgs k = to_args(*args);
        const cudaStream_t s = (cudaStream_t)stream;
        Failure failure;
        qsa_query_k<<<dim3(k.heads, k.m), k.dim, 0, s>>>(k);
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        if (failure.err == cudaSuccess) {
            qsa_key_k<<<k.m / k.ratio + 1, k.dim, 0, s>>>(k);
            failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        }
        if (failure.err == cudaSuccess) {
            qsa_ring_k<<<1, k.dim, 0, s>>>(k);
            failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        }
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_qsa_score_launch(const inference_cuda_qsa_score_args *args,
                                               void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (args == NULL || !valid_score(*args, stream)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const inference_cuda_qsa_score_args &a = *args;
        int grid = (a.cap_blocks + kScoreWarps - 1) / kScoreWarps;
        grid = grid < kMaxScoreBlocks ? grid : kMaxScoreBlocks;
        Failure failure;
        const ScoreArgs k{(const float *)a.queries, (const float *)a.keys, (float *)a.scores,
                          (const int *)a.pos,       (int *)a.status,        a.heads,
                          a.dim,                    a.ratio,                a.cap_blocks,
                          a.pos0,                   a.m};
        qsa_score_k<<<dim3(grid, a.m), kScoreThreads, 0, (cudaStream_t)stream>>>(k);
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_qsa_index_int8g32_launch(const inference_cuda_qsa_index_args *args,
                                                       void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (args == NULL || !valid_index_with_format(*args, stream, true)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const IndexArgs k = to_args(*args);
        const cudaStream_t s = (cudaStream_t)stream;
        Failure failure;
        qsa_query_k<<<dim3(k.heads, k.m), k.dim, 0, s>>>(k);
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        if (failure.err == cudaSuccess) {
            qsa_key_int8g32_k<<<k.m / k.ratio + 1, k.dim, 0, s>>>(k);
            failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        }
        if (failure.err == cudaSuccess) {
            qsa_ring_k<<<1, k.dim, 0, s>>>(k);
            failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        }
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_qsa_score_int8g32_launch(const inference_cuda_qsa_score_args *args,
                                                       void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (args == NULL || !valid_score_with_format(*args, stream, true)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const inference_cuda_qsa_score_args &a = *args;
        int grid = (a.cap_blocks + kScoreWarps - 1) / kScoreWarps;
        grid = grid < kMaxScoreBlocks ? grid : kMaxScoreBlocks;
        Failure failure;
        const ScoreArgs k{(const float *)a.queries, (const float *)a.keys, (float *)a.scores,
                          (const int *)a.pos,       (int *)a.status,        a.heads,
                          a.dim,                    a.ratio,                a.cap_blocks,
                          a.pos0,                   a.m};
        const size_t smem = (size_t)a.heads * (size_t)a.dim * sizeof(float);
        qsa_score_int8g32_k<<<dim3(grid, a.m), kScoreThreads, smem, (cudaStream_t)stream>>>(k);
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}
