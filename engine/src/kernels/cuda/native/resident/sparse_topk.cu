/* The sparse-attention deterministic top-K kernel of the resident decode step: one block of 512
 * threads per KV head. A four-level 8-bit radix select over a shared histogram finds the bit
 * pattern of the take-th largest candidate score (scores are non-negative f32, so their bit
 * patterns rank as unsigned integers); two tiled exclusive-prefix fill passes then emit the
 * strictly-greater cells and the lowest-index ties, each ascending, followed by the sink cells
 * and the recent window. The contract is in `resident/sparse_topk.h`; the poison rule mirrors
 * attn_prep and kv8_append.
 */
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#include "abi.h"
#include "device.h"
#include "resident/sparse_topk.h"

namespace {

constexpr int kThreads = 512;
constexpr int kWarps = kThreads / 32;
constexpr int kMassThreads = 128;
constexpr int kMassWarps = kMassThreads / 32;
constexpr int kMaxMassGridX = 256;
constexpr int kMaxKvHeads = 64;
constexpr int kMaxCells = (1 << 30) - 1;
constexpr int kMaxTopK = 1 << 24;
constexpr int kMaxPackedBlocks = 65536;
constexpr int kMaxPackedTopK = 4096;
constexpr unsigned short kOrderedF16NaN = 0x0001u;
// Mask 4 of StepParams.status (invalid step state); equals
// INFERENCE_CUDA_STATUS_INVALID_STEP_STATE of resident/step_params.h, as attn_prep.cu.
constexpr int kStatusInvalidStepState = 4;

struct Args {
    const float *scores;  // [n_kv_head][cells]
    unsigned *indices;    // [n_kv_head][top_k + sink + recent]
    unsigned *counts;     // [n_kv_head]
    const int *pos_dev;
    int *status;
    int n_kv_head, cells, top_k, sink, recent;
};

struct BlockMassArgs {
    const float *scores;  // [n_kv_head][cells]
    float *block_sums;    // [n_kv_head][blocks]
    const int *pos_dev;
    int *status;
    int n_kv_head, cells, block_tokens, blocks, sink, recent;
};

struct PackedArgs {
    const float *scores;    // [n_kv_head][blocks]
    unsigned *indices;      // [n_kv_head][top_k + sink + recent]
    unsigned *packed_keys;  // NULL or [n_kv_head][top_k + sink + recent]
    unsigned *counts;       // [n_kv_head]
    const int *active_blocks;
    int *status;
    int n_kv_head, blocks, top_k, sink, recent;
};

// Bit-exact f32 -> ordered f16 key immune to `-use_fast_math` NaN folding.
__device__ inline unsigned short ordered_f16_from_f32(float x) {
    const unsigned int u = __float_as_uint(x);
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u) {
        return kOrderedF16NaN;
    }
    unsigned short h = __half_as_ushort(__float2half_rn(x));
    if ((h & 0x7c00u) == 0x7c00u && (h & 0x03ffu) != 0u) {
        return kOrderedF16NaN;
    }
    if (h == 0x8000u) h = 0x0000u;
    return (h & 0x8000u) ? (unsigned short)(~h & 0xffffu) : (unsigned short)(h ^ 0x8000u);
}

__global__ void sparse_topk_k(Args a) {
    // Poison rule, as in attn_prep and kv8_append: the device word decides the kv length,
    // tested in 64 bits against the cells (and against a candidate-free selection) before any
    // other memory access. A refused launch writes nothing and ORs mask 4 into status (one
    // thread, integer atomic).
    const int kv_len = *a.pos_dev + 1;
    if (*a.pos_dev < 0 || (long long)*a.pos_dev + 1 > a.cells ||
        kv_len <= a.sink + a.recent) {
        if (blockIdx.x == 0 && threadIdx.x == 0) atomicOr(a.status, kStatusInvalidStepState);
        return;
    }
    const int kvh = blockIdx.x, tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int lo = a.sink, hi = kv_len - a.recent;
    const int candidates = hi - lo;
    const int take = candidates < a.top_k ? candidates : a.top_k;
    __shared__ unsigned hist_w[kWarps][256];
    __shared__ unsigned hist[256];
    __shared__ unsigned warp_ge[kWarps];
    __shared__ unsigned prefix_s;
    __shared__ unsigned threshold_bits;
    __shared__ int greater_count;
    __shared__ unsigned tile_g, tile_e;  // tile totals: one writer, read by all for the carries

    const float *plane = a.scores + (size_t)kvh * a.cells;
    unsigned *out = a.indices + (size_t)kvh * (a.top_k + a.sink + a.recent);

    // Radix select, 8 bits per level from the top: per-warp shared histograms with warp-peer
    // aggregation avoid cross-warp atomic serialization on dense near-zero score buckets while
    // preserving exact bucket counts.
    unsigned prefix = 0u;
    int remaining = take;
    if (tid == 0) prefix_s = 0u;
    for (int level = 3; level >= 0; --level) {
        for (int idx = tid; idx < kWarps * 256; idx += kThreads) {
            (&hist_w[0][0])[idx] = 0u;
        }
        __syncthreads();
        const int shift = level * 8;
        const unsigned mask = (level == 3) ? 0u : (0xffffffffu << ((level + 1) * 8));
        for (int base = lo; base < hi; base += kThreads) {
            const int t = base + tid;
            int bucket = -1;
            if (t < hi) {
                const unsigned bits = __float_as_uint(plane[t]);
                if ((bits & mask) == prefix_s) bucket = (int)((bits >> shift) & 255);
            }
            const unsigned active = __ballot_sync(0xffffffffu, bucket >= 0);
            if (bucket >= 0) {
#if __CUDA_ARCH__ >= 700
                const unsigned peers = __match_any_sync(active, bucket);
                if (lane == (__ffs(peers) - 1)) {
                    hist_w[warp][bucket] += (unsigned)__popc(peers);
                }
#else
                (void)active;
                atomicAdd(&hist_w[warp][bucket], 1u);
#endif
            }
            __syncwarp(0xffffffffu);
        }
        __syncthreads();
        for (int b = tid; b < 256; b += kThreads) {
            unsigned sum = 0u;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) sum += hist_w[w][b];
            hist[b] = sum;
        }
        __syncthreads();
        if (tid == 0) {
            unsigned above = 0u;
            int bucket = 255;
            for (; bucket >= 0; --bucket) {
                const unsigned cum = above + hist[bucket];
                if (cum >= (unsigned)remaining) break;
                above = cum;
            }
            prefix |= (unsigned)bucket << shift;
            remaining -= (int)above;
            prefix_s = prefix;
        }
        __syncthreads();
    }
    if (tid == 0) {
        threshold_bits = prefix_s;
        greater_count = 0;
    }
    __syncthreads();

    // Pass 0: count strictly-greater cells in registers and reduce once across warps.
    const unsigned threshold = threshold_bits;
    {
        unsigned local_g = 0u;
        for (int t = lo + tid; t < hi; t += kThreads) {
            if (__float_as_uint(plane[t]) > threshold) ++local_g;
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            local_g += __shfl_down_sync(0xffffffffu, local_g, off);
        }
        if (lane == 0) warp_ge[warp] = local_g;
        __syncthreads();
        if (warp == 0) {
            unsigned v = (lane < kWarps) ? warp_ge[lane] : 0u;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                v += __shfl_down_sync(0xffffffffu, v, off);
            }
            if (lane == 0) greater_count = (int)v;
        }
        __syncthreads();
    }

    // Pass 1: emit strictly-greater cells and lowest-index ties in ascending cell order via a
    // packed (e << 16 | g) two-level warp scan (tile count <= 512 < 65536, so lower 16 bits never
    // carry into upper 16 bits).
    {
        unsigned carry_g = 0u, carry_e = 0u;
        const unsigned need = (unsigned)(take - greater_count);
        for (int base = lo; base < hi; base += kThreads) {
            const int n = (hi - base) < kThreads ? (hi - base) : kThreads;
            unsigned g = 0u, e = 0u;
            if (tid < n) {
                const unsigned bits = __float_as_uint(plane[base + tid]);
                g = (bits > threshold) ? 1u : 0u;
                e = (bits == threshold) ? 1u : 0u;
            }
            unsigned ge = (e << 16) | g;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const unsigned up = __shfl_up_sync(0xffffffffu, ge, off);
                if (lane >= off) ge += up;
            }
            if (lane == 31) warp_ge[warp] = ge;
            __syncthreads();
            if (warp == 0) {
                unsigned wv = (lane < kWarps) ? warp_ge[lane] : 0u;
#pragma unroll
                for (int off = 1; off < 16; off <<= 1) {
                    const unsigned up = __shfl_up_sync(0xffffffffu, wv, off);
                    if (lane >= off) wv += up;
                }
                if (lane < kWarps) warp_ge[lane] = wv;
                if (lane == kWarps - 1) {
                    tile_g = wv & 0xffffu;
                    tile_e = wv >> 16;
                }
            }
            __syncthreads();
            const unsigned w_prefix = (warp > 0) ? warp_ge[warp - 1] : 0u;
            const unsigned ge_inc = ge + w_prefix;
            if (tid < n) {
                const unsigned g_inc = ge_inc & 0xffffu;
                const unsigned e_inc = ge_inc >> 16;
                const unsigned gb = carry_g + g_inc - g;
                const unsigned eb = carry_e + e_inc - e;
                unsigned rank = 0xffffffffu;
                if (g != 0u) {
                    rank = gb + (eb < need ? eb : need);
                } else if (e != 0u && eb < need) {
                    rank = gb + eb;
                }
                if (rank != 0xffffffffu) out[rank] = (unsigned)(base + tid);
            }
            carry_g += tile_g;
            carry_e += tile_e;
            __syncthreads();
        }
    }

    // Sinks and the recent window after the selected cells, then the head's count.
    for (int i = tid; i < a.sink; i += kThreads) out[take + i] = (unsigned)i;
    for (int j = tid; j < a.recent; j += kThreads)
        out[take + a.sink + j] = (unsigned)(kv_len - a.recent + j);
    if (tid == 0) a.counts[kvh] = (unsigned)(take + a.sink + a.recent);
}

__global__ void sparse_block_mass_k(BlockMassArgs a) {
    // Same poison check as sparse_topk_k; promote to 64-bit before +1 so INT_MAX does not wrap.
    const long long pos_val = (long long)(*a.pos_dev);
    const long long kv_len_ll = pos_val + 1;
    if (pos_val < 0 || kv_len_ll > a.cells || kv_len_ll <= (long long)a.sink + a.recent) {
        if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) {
            atomicOr(a.status, kStatusInvalidStepState);
        }
        return;
    }
    const long long cand_end_limit = kv_len_ll - a.recent;
    const int kvh = (int)blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ double warp_sums[kMassWarps];

    const float *plane = a.scores + (size_t)kvh * a.cells;
    float *out = a.block_sums + (size_t)kvh * a.blocks;

    for (int b = (int)blockIdx.x; b < a.blocks; b += (int)gridDim.x) {
        const long long b_start = (long long)b * a.block_tokens;
        const long long b_end = b_start + a.block_tokens;
        const long long cand_lo = b_start > a.sink ? b_start : a.sink;
        const long long cand_hi = b_end < cand_end_limit ? b_end : cand_end_limit;

        double sum = 0.0;
        for (long long t = cand_lo + tid; t < cand_hi; t += kMassThreads) {
            const float v = plane[t];
            if (isfinite(v) && v > 0.0f) sum += (double)v;
        }
        for (int off = 16; off > 0; off >>= 1) {
            sum += __shfl_down_sync(0xffffffffu, sum, off);
        }
        if (lane == 0) warp_sums[warp] = sum;
        __syncthreads();
        if (warp == 0) {
            double block_sum = (lane < kMassWarps) ? warp_sums[lane] : 0.0;
            for (int off = kMassWarps / 2; off > 0; off >>= 1) {
                block_sum += __shfl_down_sync(0xffffffffu, block_sum, off);
            }
            if (lane == 0) out[b] = (float)block_sum;
        }
        __syncthreads();
    }
}

bool aligned_to(const void *p, uintptr_t n) { return ((uintptr_t)p & (n - 1)) == 0; }

bool valid_head_cells_window(int n_kv_head, int cells, int sink, int recent) {
    return n_kv_head >= 1 && n_kv_head <= kMaxKvHeads && cells >= 1 && cells <= kMaxCells &&
           sink >= 0 && recent >= 0 && (long long)sink + recent < cells;
}

bool valid_args(const inference_cuda_sparse_topk_args *in) {
    if (in == NULL || in->scores == NULL || in->indices == NULL || in->counts == NULL ||
        in->pos == NULL || in->status == NULL) {
        return false;
    }
    if (!(aligned_to(in->scores, 4) && aligned_to(in->indices, 4) &&
          aligned_to(in->counts, 4) && aligned_to(in->pos, 4) &&
          aligned_to(in->status, 4))) {
        return false;
    }
    return valid_head_cells_window(in->n_kv_head, in->cells, in->sink, in->recent) &&
           in->top_k >= 1 && in->top_k <= kMaxTopK;
}

bool valid_block_mass_args(const inference_cuda_sparse_block_mass_args *in) {
    if (in == NULL || in->scores == NULL || in->block_sums == NULL || in->pos == NULL ||
        in->status == NULL) {
        return false;
    }
    if (!(aligned_to(in->scores, 4) && aligned_to(in->block_sums, 4) &&
          aligned_to(in->pos, 4) && aligned_to(in->status, 4))) {
        return false;
    }
    if (!valid_head_cells_window(in->n_kv_head, in->cells, in->sink, in->recent)) {
        return false;
    }
    if (in->block_tokens < 1 || in->block_tokens > in->cells) {
        return false;
    }
    const long long expected_blocks =
        ((long long)in->cells + in->block_tokens - 1) / in->block_tokens;
    return in->blocks >= 1 && (long long)in->blocks == expected_blocks;
}

__global__ void sparse_topk_packed_k(PackedArgs a) {
    const int active = *a.active_blocks;
    if (active < 0 || active > a.blocks || active <= a.sink + a.recent) {
        if (blockIdx.x == 0 && threadIdx.x == 0) atomicOr(a.status, kStatusInvalidStepState);
        return;
    }
    const int kvh = blockIdx.x, tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int lo = a.sink, hi = active - a.recent;
    const int candidates = hi - lo;
    const int take = candidates < a.top_k ? candidates : a.top_k;
    const int row = a.top_k + a.sink + a.recent;

    union PackedWorkspace {
        unsigned hist_w[kWarps][256];
        unsigned keys[kMaxPackedTopK];
    };
    __shared__ PackedWorkspace ws;
    __shared__ unsigned hist[256];
    __shared__ unsigned warp_ge[kWarps];
    __shared__ unsigned prefix_s;
    __shared__ unsigned threshold_hi;
    __shared__ int greater_count;
    __shared__ unsigned tile_g, tile_e;

    const float *plane = a.scores + (size_t)kvh * a.blocks;
    unsigned *out_idx = a.indices + (size_t)kvh * row;
    unsigned *out_keys = a.packed_keys ? (a.packed_keys + (size_t)kvh * row) : NULL;

    unsigned prefix = 0u;
    int remaining = take;
    if (tid == 0) prefix_s = 0u;
    for (int level = 1; level >= 0; --level) {
        for (int idx = tid; idx < kWarps * 256; idx += kThreads) {
            (&ws.hist_w[0][0])[idx] = 0u;
        }
        __syncthreads();
        const int shift = level * 8;
        const unsigned mask = (level == 1) ? 0u : 0xff00u;
        for (int base = lo; base < hi; base += kThreads) {
            const int b = base + tid;
            int bucket = -1;
            if (b < hi) {
                const unsigned hi16 = (unsigned)ordered_f16_from_f32(plane[b]);
                if ((hi16 & mask) == prefix_s) bucket = (int)((hi16 >> shift) & 255u);
            }
            const unsigned active_mask = __ballot_sync(0xffffffffu, bucket >= 0);
            if (bucket >= 0) {
#if __CUDA_ARCH__ >= 700
                const unsigned peers = __match_any_sync(active_mask, bucket);
                if (lane == (__ffs(peers) - 1)) {
                    ws.hist_w[warp][bucket] += (unsigned)__popc(peers);
                }
#else
                (void)active_mask;
                atomicAdd(&ws.hist_w[warp][bucket], 1u);
#endif
            }
            __syncwarp(0xffffffffu);
        }
        __syncthreads();
        for (int b = tid; b < 256; b += kThreads) {
            unsigned sum = 0u;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) sum += ws.hist_w[w][b];
            hist[b] = sum;
        }
        __syncthreads();
        if (tid == 0) {
            unsigned above = 0u;
            int bucket = 255;
            for (; bucket > 0; --bucket) {
                const unsigned cum = above + hist[bucket];
                if (cum >= (unsigned)remaining) break;
                above = cum;
            }
            prefix |= (unsigned)bucket << shift;
            remaining -= (int)above;
            prefix_s = prefix;
        }
        __syncthreads();
    }
    if (tid == 0) {
        threshold_hi = prefix_s;
        greater_count = 0;
    }
    __syncthreads();

    const unsigned threshold = threshold_hi;
    {
        unsigned local_g = 0u;
        for (int b = lo + tid; b < hi; b += kThreads) {
            if ((unsigned)ordered_f16_from_f32(plane[b]) > threshold) ++local_g;
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            local_g += __shfl_down_sync(0xffffffffu, local_g, off);
        }
        if (lane == 0) warp_ge[warp] = local_g;
        __syncthreads();
        if (warp == 0) {
            unsigned v = (lane < kWarps) ? warp_ge[lane] : 0u;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                v += __shfl_down_sync(0xffffffffu, v, off);
            }
            if (lane == 0) greater_count = (int)v;
        }
        __syncthreads();
    }

    // Collect packed keys into ws.keys (ws.hist_w is dead after the __syncthreads above).
    {
        unsigned carry_g = 0u, carry_e = 0u;
        const unsigned need = (unsigned)(take - greater_count);
        for (int base = lo; base < hi; base += kThreads) {
            const int n = (hi - base) < kThreads ? (hi - base) : kThreads;
            unsigned g = 0u, e = 0u, packed = 0u;
            if (tid < n) {
                const int blk = base + tid;
                const unsigned hi16 = (unsigned)ordered_f16_from_f32(plane[blk]);
                g = (hi16 > threshold) ? 1u : 0u;
                e = (hi16 == threshold) ? 1u : 0u;
                packed = (hi16 << 16) | ((~(unsigned)blk) & 0xffffu);
            }
            unsigned ge = (e << 16) | g;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const unsigned up = __shfl_up_sync(0xffffffffu, ge, off);
                if (lane >= off) ge += up;
            }
            if (lane == 31) warp_ge[warp] = ge;
            __syncthreads();
            if (warp == 0) {
                unsigned wv = (lane < kWarps) ? warp_ge[lane] : 0u;
#pragma unroll
                for (int off = 1; off < 16; off <<= 1) {
                    const unsigned up = __shfl_up_sync(0xffffffffu, wv, off);
                    if (lane >= off) wv += up;
                }
                if (lane < kWarps) warp_ge[lane] = wv;
                if (lane == kWarps - 1) {
                    tile_g = wv & 0xffffu;
                    tile_e = wv >> 16;
                }
            }
            __syncthreads();
            const unsigned w_prefix = (warp > 0) ? warp_ge[warp - 1] : 0u;
            const unsigned ge_inc = ge + w_prefix;
            if (tid < n) {
                const unsigned g_inc = ge_inc & 0xffffu;
                const unsigned e_inc = ge_inc >> 16;
                const unsigned gb = carry_g + g_inc - g;
                const unsigned eb = carry_e + e_inc - e;
                unsigned rank = 0xffffffffu;
                if (g != 0u) {
                    rank = gb + (eb < need ? eb : need);
                } else if (e != 0u && eb < need) {
                    rank = gb + eb;
                }
                if (rank != 0xffffffffu) ws.keys[rank] = packed;
            }
            carry_g += tile_g;
            carry_e += tile_e;
            __syncthreads();
        }
    }

    // Pad with 0 (strictly below every valid key >= 0x0001_0000) and bitonic-sort descending.
    unsigned pad_n = 1u;
    while (pad_n < (unsigned)take) pad_n <<= 1;
    for (unsigned i = (unsigned)take + tid; i < pad_n; i += kThreads) ws.keys[i] = 0u;
    __syncthreads();
    for (unsigned k = 2u; k <= pad_n; k <<= 1) {
        for (unsigned j = k >> 1; j > 0u; j >>= 1) {
            for (unsigned i = tid; i < pad_n; i += kThreads) {
                const unsigned ixj = i ^ j;
                if (ixj > i) {
                    const unsigned a_val = ws.keys[i];
                    const unsigned b_val = ws.keys[ixj];
                    const bool want_desc = (i & k) == 0u;
                    if (want_desc ? (a_val < b_val) : (a_val > b_val)) {
                        ws.keys[i] = b_val;
                        ws.keys[ixj] = a_val;
                    }
                }
            }
            __syncthreads();
        }
    }

    for (int i = tid; i < take; i += kThreads) {
        const unsigned key = ws.keys[i];
        out_idx[i] = (~key) & 0xffffu;
        if (out_keys) out_keys[i] = key;
    }
    for (int i = tid; i < a.sink; i += kThreads) {
        out_idx[take + i] = (unsigned)i;
        if (out_keys) out_keys[take + i] = 0u;
    }
    for (int j = tid; j < a.recent; j += kThreads) {
        out_idx[take + a.sink + j] = (unsigned)(active - a.recent + j);
        if (out_keys) out_keys[take + a.sink + j] = 0u;
    }
    if (tid == 0) a.counts[kvh] = (unsigned)(take + a.sink + a.recent);
}

bool valid_packed_args(const inference_cuda_sparse_topk_packed_args *in) {
    if (in == NULL || in->scores == NULL || in->indices == NULL || in->counts == NULL ||
        in->active_blocks == NULL || in->status == NULL) {
        return false;
    }
    if (!(aligned_to(in->scores, 4) && aligned_to(in->indices, 4) &&
          aligned_to(in->counts, 4) && aligned_to(in->active_blocks, 4) &&
          aligned_to(in->status, 4) &&
          (in->packed_keys == NULL || aligned_to(in->packed_keys, 4)))) {
        return false;
    }
    return in->n_kv_head >= 1 && in->n_kv_head <= kMaxKvHeads && in->blocks >= 1 &&
           in->blocks <= kMaxPackedBlocks && in->top_k >= 1 && in->top_k <= kMaxPackedTopK &&
           in->sink >= 0 && in->recent >= 0 &&
           (long long)in->sink + in->recent < in->blocks;
}

Failure launch_packed(const PackedArgs &a, cudaStream_t s) {
    Failure failure;
    sparse_topk_packed_k<<<a.n_kv_head, kThreads, 0, s>>>(a);
    failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
    return failure;
}

Failure launch(const Args &a, cudaStream_t s) {
    Failure failure;
    sparse_topk_k<<<a.n_kv_head, kThreads, 0, s>>>(a);
    failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
    return failure;
}

Failure launch_block_mass(const BlockMassArgs &a, cudaStream_t s) {
    Failure failure;
    const int grid_x = a.blocks < kMaxMassGridX ? a.blocks : kMaxMassGridX;
    const dim3 grid((unsigned)grid_x, (unsigned)a.n_kv_head);
    sparse_block_mass_k<<<grid, kMassThreads, 0, s>>>(a);
    failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
    return failure;
}

}  // namespace

extern "C" int inference_cuda_sparse_topk_launch(const inference_cuda_sparse_topk_args *in,
                                                 void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (!valid_args(in)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        Args a = {};
        a.scores = (const float *)in->scores;
        a.indices = (unsigned *)in->indices;
        a.counts = (unsigned *)in->counts;
        a.pos_dev = (const int *)in->pos;
        a.status = (int *)in->status;
        a.n_kv_head = in->n_kv_head;
        a.cells = in->cells;
        a.top_k = in->top_k;
        a.sink = in->sink;
        a.recent = in->recent;
        const Failure failure = launch(a, (cudaStream_t)stream);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_sparse_block_mass_launch(
    const inference_cuda_sparse_block_mass_args *in, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (!valid_block_mass_args(in)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        BlockMassArgs a = {};
        a.scores = (const float *)in->scores;
        a.block_sums = (float *)in->block_sums;
        a.pos_dev = (const int *)in->pos;
        a.status = (int *)in->status;
        a.n_kv_head = in->n_kv_head;
        a.cells = in->cells;
        a.block_tokens = in->block_tokens;
        a.blocks = in->blocks;
        a.sink = in->sink;
        a.recent = in->recent;
        const Failure failure = launch_block_mass(a, (cudaStream_t)stream);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_sparse_topk_packed_launch(
    const inference_cuda_sparse_topk_packed_args *in, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (!valid_packed_args(in)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        PackedArgs a = {};
        a.scores = (const float *)in->scores;
        a.indices = (unsigned *)in->indices;
        a.packed_keys = (unsigned *)in->packed_keys;
        a.counts = (unsigned *)in->counts;
        a.active_blocks = (const int *)in->active_blocks;
        a.status = (int *)in->status;
        a.n_kv_head = in->n_kv_head;
        a.blocks = in->blocks;
        a.top_k = in->top_k;
        a.sink = in->sink;
        a.recent = in->recent;
        const Failure failure = launch_packed(a, (cudaStream_t)stream);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}
