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

/* Block (t, kh): thread d of head_dim lanes. The kGroup query heads of kv head kh share one
 * pass over the keys, so each k and v row is read once per kv head. A thread keeps its lane of
 * every head's query, accumulator, running maximum and denominator in registers. */
template <int kHeadDim, int kGroup>
__global__ void attn_full_rows_k(const float *__restrict__ q, const float *__restrict__ gate,
                                 const float *__restrict__ k, const float *__restrict__ v,
                                 float *__restrict__ out, int m, int q_off, int gate_off,
                                 int gate_step, int k_off, int v_off, int out_off, int ld_q,
                                 int ld_gate, int ld_k, int ld_v, int ld_out, float scale) {
    constexpr int kWarps = kHeadDim / 32;
    __shared__ float warp_sum[kWarps][kGroup];

    const int64_t t = blockIdx.x;
    const int h0 = blockIdx.y * kGroup;
    const int d = threadIdx.x;
    const int lane = d & 31;
    const int warp = d >> 5;

    float query[kGroup];
    float acc[kGroup];
    float run_max[kGroup];
    float den[kGroup];
#pragma unroll
    for (int g = 0; g < kGroup; ++g) {
        query[g] = q[t * ld_q + q_off + (h0 + g) * kHeadDim + d];
        acc[g] = 0.0f;
        run_max[g] = -INFINITY;
        den[g] = 0.0f;
    }

    const float *k_lane = k + k_off + blockIdx.y * kHeadDim + d;
    const float *v_lane = v + v_off + blockIdx.y * kHeadDim + d;

    for (int j = 0; j < m; ++j) {
        const float key = k_lane[(int64_t)j * ld_k];
        const float value = v_lane[(int64_t)j * ld_v];
#pragma unroll
        for (int g = 0; g < kGroup; ++g) {
            float s = query[g] * key;
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                s += __shfl_down_sync(kFull, s, offset);
            }
            if (lane == 0) {
                warp_sum[warp][g] = s;
            }
        }
        __syncthreads();
#pragma unroll
        for (int g = 0; g < kGroup; ++g) {
            float s = warp_sum[0][g];
#pragma unroll
            for (int w = 1; w < kWarps; ++w) {
                s += warp_sum[w][g];
            }
            s *= scale;
            /* Online softmax: rescale what the earlier keys accumulated, then add this key. */
            const float new_max = fmaxf(run_max[g], s);
            const float kept = expf(run_max[g] - new_max);
            const float p = expf(s - new_max);
            run_max[g] = new_max;
            den[g] = den[g] * kept + p;
            acc[g] = acc[g] * kept + p * value;
        }
        /* Every thread read warp_sum before the next key overwrites it. */
        __syncthreads();
    }

#pragma unroll
    for (int g = 0; g < kGroup; ++g) {
        float o = acc[g] / den[g];
        if (gate != NULL) {
            const float gate_lane =
                gate[t * ld_gate + gate_off + (h0 + g) * gate_step + d];
            o *= 1.0f / (1.0f + expf(-gate_lane));
        }
        out[t * ld_out + out_off + (h0 + g) * kHeadDim + d] = o;
    }
}

template <int kHeadDim, int kGroup>
void launch_group(const inference_cuda_attn_full_rows_args *a, void *stream, Failure &failure) {
    const dim3 grid(a->m, a->n_kv_head);
    attn_full_rows_k<kHeadDim, kGroup><<<grid, kHeadDim, 0, (cudaStream_t)stream>>>(
        (const float *)a->q, (const float *)a->gate, (const float *)a->k, (const float *)a->v,
        (float *)a->out, a->m, a->q_off, a->gate_off, a->gate_step, a->k_off, a->v_off, a->out_off,
        a->ld_q, a->ld_gate, a->ld_k, a->ld_v, a->ld_out, a->scale);
    failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
}

/* One instantiation per group; valid_shape admits only these five. */
template <int kHeadDim>
void launch_dim(const inference_cuda_attn_full_rows_args *a, void *stream, Failure &failure) {
    switch (a->n_head / a->n_kv_head) {
        case 1: launch_group<kHeadDim, 1>(a, stream, failure); break;
        case 2: launch_group<kHeadDim, 2>(a, stream, failure); break;
        case 4: launch_group<kHeadDim, 4>(a, stream, failure); break;
        case 8: launch_group<kHeadDim, 8>(a, stream, failure); break;
        default: launch_group<kHeadDim, 16>(a, stream, failure); break;
    }
}

Failure launch(const inference_cuda_attn_full_rows_args *a, void *stream) {
    Failure failure;
    if (a->head_dim == 128) {
        launch_dim<128>(a, stream, failure);
    } else {
        launch_dim<256>(a, stream, failure); // valid_shape admits only 128 and 256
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
