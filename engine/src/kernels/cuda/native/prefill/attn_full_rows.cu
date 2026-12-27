/* Argument validation and the one launch of attn_full_rows (contract: prefill/attn_full_rows.h).
 * The entry follows swiglu_rows.cu (validate everything before any CUDA call, try/catch, C
 * types only). Built in CUDA_SOURCES without -use_fast_math, so the softmax and the gate use
 * IEEE expf and division. */
#include "prefill/attn_full_rows.h"

#include <cuda_runtime.h>

#include <math.h>
#include <stdint.h>

#include "abi.h"
#include "device.h"

namespace {

constexpr int kMaxRows = 32768;  // 8 x the 4,096-row chunk cap
constexpr int kMaxHeads = 64;
constexpr int kMaxKvHeads = 16;  // one block row per kv head; the grid's y limit is 65,535
constexpr unsigned kFull = 0xffffffffu; // head_dim is a multiple of 32, so no warp is partial

bool aligned16(const void *p) { return ((uintptr_t)p & 15) == 0; }

bool multiple4(int n) { return n >= 0 && n % 4 == 0; }

bool is_group(int group) {
    return group == 1 || group == 2 || group == 4 || group == 8 || group == 16;
}

/* A row leading dimension is a multiple of 4 and covers the heads the call places in a row. */
bool rows_fit(int ld, int off, int heads, int head_dim) {
    return multiple4(ld) && (long long)ld >= (long long)off + (long long)heads * head_dim;
}

bool valid_shape(const inference_cuda_attn_full_rows_args *a) {
    const bool rows = a->m >= 1 && a->m <= kMaxRows;
    const bool heads = a->n_head >= 1 && a->n_head <= kMaxHeads && a->n_kv_head >= 1 &&
                       a->n_kv_head <= kMaxKvHeads;
    const bool group = heads && a->n_head % a->n_kv_head == 0 &&
                       is_group(a->n_head / a->n_kv_head);
    const bool dim = a->head_dim == 128 || a->head_dim == 256;
    const bool offsets = multiple4(a->q_off) && multiple4(a->gate_off) &&
                         multiple4(a->gate_step) && multiple4(a->k_off) &&
                         multiple4(a->v_off) && multiple4(a->out_off);
    const bool q = rows_fit(a->ld_q, a->q_off, a->n_head, a->head_dim);
    const bool gate = multiple4(a->ld_gate) &&
                      (long long)a->ld_gate >= (long long)a->gate_off +
                                              (long long)(a->n_head - 1) * a->gate_step +
                                              a->head_dim;
    const bool k = rows_fit(a->ld_k, a->k_off, a->n_kv_head, a->head_dim);
    const bool v = rows_fit(a->ld_v, a->v_off, a->n_kv_head, a->head_dim);
    const bool out = rows_fit(a->ld_out, a->out_off, a->n_head, a->head_dim);
    return rows && group && dim && offsets && q && gate && k && v && out && isfinite(a->scale);
}

/* Floats of a row extent; valid_shape bounds every factor, so the 64-bit products cannot wrap. */
size_t extent(int m, int ld, int off, int heads, int head_dim) {
    return (size_t)(m - 1) * (size_t)ld + (size_t)off + (size_t)heads * (size_t)head_dim;
}

/* Floats of the gate extent: the heads sit gate_step apart, the last one is head_dim wide. */
size_t gate_extent(const inference_cuda_attn_full_rows_args *a) {
    return (size_t)(a->m - 1) * (size_t)a->ld_gate + (size_t)a->gate_off +
           (size_t)(a->n_head - 1) * (size_t)a->gate_step + (size_t)a->head_dim;
}

bool apart(const void *a, size_t a_bytes, const void *b, size_t b_bytes) {
    return (uintptr_t)a + a_bytes <= (uintptr_t)b || (uintptr_t)b + b_bytes <= (uintptr_t)a;
}

/* The written out extent against every input extent; a NULL gate has none. */
bool out_apart(const inference_cuda_attn_full_rows_args *a, size_t out_bytes) {
    const size_t q = extent(a->m, a->ld_q, a->q_off, a->n_head, a->head_dim) * 4;
    const size_t k = extent(a->m, a->ld_k, a->k_off, a->n_kv_head, a->head_dim) * 4;
    const size_t v = extent(a->m, a->ld_v, a->v_off, a->n_kv_head, a->head_dim) * 4;
    if (!apart(a->out, out_bytes, a->q, q) || !apart(a->out, out_bytes, a->k, k) ||
        !apart(a->out, out_bytes, a->v, v)) {
        return false;
    }
    if (a->gate == NULL) {
        return true;
    }
    const size_t gate = gate_extent(a) * 4;
    return apart(a->out, out_bytes, a->gate, gate);
}

bool valid_attn_full_rows(const inference_cuda_attn_full_rows_args *a) {
    if (a == NULL || a->q == NULL || a->k == NULL || a->v == NULL || a->out == NULL ||
        !aligned16(a->q) || !aligned16(a->k) || !aligned16(a->v) || !aligned16(a->out) ||
        (a->gate != NULL && !aligned16(a->gate)) || !valid_shape(a)) {
        return false;
    }
    const size_t out = extent(a->m, a->ld_out, a->out_off, a->n_head, a->head_dim) * 4;
    return out_apart(a, out);
}

/* Shared-memory tiled pure-FP32 FlashAttention-2-style kernel (Bc = 32 keys per tile,
 * 8 warps = 256 threads per block, float4 coalesced transfers, warp-parallel online softmax).
 * Only two instantiations exist:
 *   - kHeadDim = 128, kQPerWarp = 4 (32 queries/block, K+V in 32,768 B smem, 2 barriers/tile)
 *   - kHeadDim = 256, kQPerWarp = 2 (16 queries/block, K reused by V in 32,768 B smem, 4 barriers/tile)
 * Zero narrowing to FP16/TF32; IEEE expf and division; fixed deterministic reduction order. */
constexpr int kTileKeys = 32;
constexpr int kThreads = 256;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(kFull, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(kFull, v, offset));
    }
    return v;
}

__device__ __forceinline__ float4 scale_gated(float4 acc, float den, bool has_gate, float4 g) {
    float4 o;
    o.x = acc.x / den;
    o.y = acc.y / den;
    o.z = acc.z / den;
    o.w = acc.w / den;
    if (has_gate) {
        o.x *= 1.0f / (1.0f + expf(-g.x));
        o.y *= 1.0f / (1.0f + expf(-g.y));
        o.z *= 1.0f / (1.0f + expf(-g.z));
        o.w *= 1.0f / (1.0f + expf(-g.w));
    }
    return o;
}

template <int kHeadDim, int kQPerWarp>
__global__ void __launch_bounds__(kThreads, 2)
attn_full_rows_k(const float *__restrict__ q, const float *__restrict__ gate,
                 const float *__restrict__ k, const float *__restrict__ v,
                 float *__restrict__ out, int m, int group_shift, int group_mask, int q_off,
                 int gate_off, int gate_step, int k_off, int v_off, int out_off, int ld_q,
                 int ld_gate, int ld_k, int ld_v, int ld_out, float scale) {
    static_assert((kHeadDim == 128 && kQPerWarp == 4) || (kHeadDim == 256 && kQPerWarp == 2),
                  "unsupported tiled attn_full_rows geometry");
    constexpr int kWarps = kThreads / 32;
    constexpr int kBlockQ = kWarps * kQPerWarp;
    constexpr int kVecsPerRow = kHeadDim / 4;
    constexpr int kTileVecs = kTileKeys * kVecsPerRow;
    constexpr int kRowShift = (kHeadDim == 128) ? 5 : 6;
    constexpr int kColMask = kVecsPerRow - 1;

    __shared__ __align__(16) float4 smem_raw[2048];
    float4 *s_k = smem_raw;
    float4 *s_v = (kHeadDim == 128) ? (smem_raw + 1024) : smem_raw;

    const int tx = (int)threadIdx.x;
    const int warp = tx >> 5;
    const int lane = tx & 31;
    const int kh = (int)blockIdx.y;
    const int group = group_mask + 1;
    const int total_q = m * group;
    const int q_base = (int)blockIdx.x * kBlockQ + warp * kQPerWarp;

    float4 q0[kQPerWarp];
    float4 q1[kQPerWarp];
    float4 acc0[kQPerWarp];
    float4 acc1[kQPerWarp];
    float run_max[kQPerWarp];
    float den[kQPerWarp];

#pragma unroll
    for (int qi = 0; qi < kQPerWarp; ++qi) {
        const int q_idx = q_base + qi;
        const bool valid_q = q_idx < total_q;
        if (valid_q) {
            const int64_t t = q_idx >> group_shift;
            const int h = kh * group + (q_idx & group_mask);
            const float *qp = q + t * ld_q + q_off + h * kHeadDim;
            q0[qi] = __ldg(reinterpret_cast<const float4 *>(qp) + lane);
            if constexpr (kHeadDim == 256) {
                q1[qi] = __ldg(reinterpret_cast<const float4 *>(qp) + lane + 32);
            } else {
                q1[qi] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        } else {
            q0[qi] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            q1[qi] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        acc0[qi] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        acc1[qi] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        run_max[qi] = -INFINITY;
        den[qi] = 0.0f;
    }

    const float *k_head = k + k_off + kh * kHeadDim;
    const float *v_head = v + v_off + kh * kHeadDim;

    for (int j0 = 0; j0 < m; j0 += kTileKeys) {
        const int tile_len = (m - j0 < kTileKeys) ? (m - j0) : kTileKeys;

#pragma unroll
        for (int idx = tx; idx < kTileVecs; idx += kThreads) {
            const int row = idx >> kRowShift;
            if (row < tile_len) {
                const int c4 = idx & kColMask;
                const int64_t j = (int64_t)(j0 + row);
                s_k[idx] = __ldg(reinterpret_cast<const float4 *>(k_head + j * ld_k) + c4);
                if constexpr (kHeadDim == 128) {
                    s_v[idx] = __ldg(reinterpret_cast<const float4 *>(v_head + j * ld_v) + c4);
                }
            }
        }
        __syncthreads();

        float my_s[kQPerWarp];
#pragma unroll
        for (int qi = 0; qi < kQPerWarp; ++qi) {
            my_s[qi] = -INFINITY;
        }
        for (int b = 0; b < tile_len; ++b) {
            const float4 *k_row = s_k + b * kVecsPerRow;
            const float4 k0 = k_row[lane];
            const float4 k1 = (kHeadDim == 256) ? k_row[lane + 32]
                                                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (int qi = 0; qi < kQPerWarp; ++qi) {
                float partial = q0[qi].x * k0.x + q0[qi].y * k0.y +
                                q0[qi].z * k0.z + q0[qi].w * k0.w;
                if constexpr (kHeadDim == 256) {
                    partial += q1[qi].x * k1.x + q1[qi].y * k1.y +
                               q1[qi].z * k1.z + q1[qi].w * k1.w;
                }
                const float dot = warp_sum(partial);
                if (lane == b) {
                    my_s[qi] = dot * scale;
                }
            }
        }

        float my_p[kQPerWarp];
#pragma unroll
        for (int qi = 0; qi < kQPerWarp; ++qi) {
            const float tile_max = warp_max(my_s[qi]);
            const float new_max = fmaxf(run_max[qi], tile_max);
            float kept = 0.0f;
            if (lane == 0) {
                kept = (run_max[qi] == -INFINITY || new_max == -INFINITY)
                           ? 0.0f
                           : expf(run_max[qi] - new_max);
            }
            kept = __shfl_sync(kFull, kept, 0);
            my_p[qi] = (lane < tile_len && new_max != -INFINITY)
                           ? expf(my_s[qi] - new_max)
                           : 0.0f;
            const float tile_den = warp_sum(my_p[qi]);
            run_max[qi] = new_max;
            den[qi] = den[qi] * kept + tile_den;
            acc0[qi].x *= kept;
            acc0[qi].y *= kept;
            acc0[qi].z *= kept;
            acc0[qi].w *= kept;
            if constexpr (kHeadDim == 256) {
                acc1[qi].x *= kept;
                acc1[qi].y *= kept;
                acc1[qi].z *= kept;
                acc1[qi].w *= kept;
            }
        }

        if constexpr (kHeadDim == 256) {
            __syncthreads();
#pragma unroll
            for (int idx = tx; idx < kTileVecs; idx += kThreads) {
                const int row = idx >> kRowShift;
                if (row < tile_len) {
                    const int c4 = idx & kColMask;
                    const int64_t j = (int64_t)(j0 + row);
                    s_v[idx] = __ldg(reinterpret_cast<const float4 *>(v_head + j * ld_v) + c4);
                }
            }
            __syncthreads();
        }

        for (int b = 0; b < tile_len; ++b) {
            const float4 *v_row = s_v + b * kVecsPerRow;
            const float4 v0 = v_row[lane];
            const float4 v1 = (kHeadDim == 256) ? v_row[lane + 32]
                                                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (int qi = 0; qi < kQPerWarp; ++qi) {
                const float p = __shfl_sync(kFull, my_p[qi], b);
                acc0[qi].x = fmaf(p, v0.x, acc0[qi].x);
                acc0[qi].y = fmaf(p, v0.y, acc0[qi].y);
                acc0[qi].z = fmaf(p, v0.z, acc0[qi].z);
                acc0[qi].w = fmaf(p, v0.w, acc0[qi].w);
                if constexpr (kHeadDim == 256) {
                    acc1[qi].x = fmaf(p, v1.x, acc1[qi].x);
                    acc1[qi].y = fmaf(p, v1.y, acc1[qi].y);
                    acc1[qi].z = fmaf(p, v1.z, acc1[qi].z);
                    acc1[qi].w = fmaf(p, v1.w, acc1[qi].w);
                }
            }
        }
        __syncthreads();
    }

    const bool has_gate = gate != NULL;
#pragma unroll
    for (int qi = 0; qi < kQPerWarp; ++qi) {
        const int q_idx = q_base + qi;
        if (q_idx < total_q) {
            const int64_t t = q_idx >> group_shift;
            const int h = kh * group + (q_idx & group_mask);
            float4 g0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 g1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (has_gate) {
                const float *gp = gate + t * ld_gate + gate_off + h * gate_step;
                g0 = __ldg(reinterpret_cast<const float4 *>(gp) + lane);
                if constexpr (kHeadDim == 256) {
                    g1 = __ldg(reinterpret_cast<const float4 *>(gp) + lane + 32);
                }
            }
            float *op = out + t * ld_out + out_off + h * kHeadDim;
            *reinterpret_cast<float4 *>(op + lane * 4) =
                scale_gated(acc0[qi], den[qi], has_gate, g0);
            if constexpr (kHeadDim == 256) {
                *reinterpret_cast<float4 *>(op + (lane + 32) * 4) =
                    scale_gated(acc1[qi], den[qi], has_gate, g1);
            }
        }
    }
}

template <int kHeadDim, int kQPerWarp>
void launch_tiled(const inference_cuda_attn_full_rows_args *a, void *stream, Failure &failure) {
    const int group = a->n_head / a->n_kv_head;
    int group_shift = 0;
    while ((1 << group_shift) < group) {
        ++group_shift;
    }
    const int group_mask = group - 1;
    const int total_q = a->m * group;
    constexpr int kBlockQ = (kThreads / 32) * kQPerWarp;
    const dim3 grid((unsigned)((total_q + kBlockQ - 1) / kBlockQ), (unsigned)a->n_kv_head);
    attn_full_rows_k<kHeadDim, kQPerWarp><<<grid, kThreads, 0, (cudaStream_t)stream>>>(
        (const float *)a->q, (const float *)a->gate, (const float *)a->k, (const float *)a->v,
        (float *)a->out, a->m, group_shift, group_mask, a->q_off, a->gate_off, a->gate_step,
        a->k_off, a->v_off, a->out_off, a->ld_q, a->ld_gate, a->ld_k, a->ld_v, a->ld_out,
        a->scale);
    failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
}

Failure launch(const inference_cuda_attn_full_rows_args *a, void *stream) {
    Failure failure;
    if (a->head_dim == 128) {
        launch_tiled<128, 4>(a, stream, failure);
    } else {
        launch_tiled<256, 2>(a, stream, failure); // valid_shape admits only 128 and 256
    }
    return failure;
}

}  // namespace

extern "C" int inference_cuda_attn_full_rows_launch(const inference_cuda_attn_full_rows_args *a,
                                                    void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (!valid_attn_full_rows(a)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        /* The launch status is the only status: the kernel has no failure of its own. */
        const Failure failure = launch(a, stream);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}
